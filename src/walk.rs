//! Núcleo de la caminata de Grover no lineal (§2.1–§2.5): moneda, fase saturable acoplada a
//! los vecinos, desplazamiento *gather* y tope absoluto con lista de trabajo local.
//! Un único código genérico en el número de canales (NC = 4 en 2D, 6 en 3D).

use crate::util::{e_eff_sat, fast_cos_sin};
use crate::QuantumSpacetimeUniverse;

/// Tolerancia relativa del tope: una celda solo reparte si E > E_cap·(1 + 5·10⁻⁷).
pub(crate) const CAP_TOLERANCE: f32 = 5e-7;

/// Moneda C(m) = cos m·I − i·sin m·G, G = (2/n_c)·J − I, aplicada sin matriz en O(n_c).
/// `psi` contiene n_c pares (Re, Im).
#[inline(always)]
pub fn apply_coin(psi: &mut [f32], nc: usize, cos_m: f32, sin_m: f32) {
    if nc == 0 || psi.len() / 2 < nc {
        return;
    }
    let f = 2.0 / nc as f32;
    let (mut sr, mut si) = (0.0f32, 0.0f32);
    for k in 0..nc {
        sr += psi[2 * k];
        si += psi[2 * k + 1];
    }
    let (fsr, fsi) = (f * sr, f * si);
    for k in 0..nc {
        let re = psi[2 * k];
        let im = psi[2 * k + 1];
        psi[2 * k] = cos_m * re + sin_m * (fsi - im);
        psi[2 * k + 1] = cos_m * im - sin_m * (fsr - re);
    }
}

/// Σ_k ψ_k por pares, (ψ₀ + ψ₁) + (ψ₂ + ψ₃) [+ (ψ₄ + ψ₅)]: el redondeo en f32 no cambia al
/// intercambiar los canales de un par (N↔S, E↔W, F↔B) ni los dos primeros pares, así que el paso
/// conserva exactamente las simetrías de reflexión de la red (un vórtice centrado no gana dipolo).
#[inline(always)]
pub(crate) fn pair_sum<const NC: usize>(p: &[f32]) -> (f32, f32) {
    let r = (p[0] + p[2]) + (p[4] + p[6]);
    let i = (p[1] + p[3]) + (p[5] + p[7]);
    if NC == 6 {
        (r + (p[8] + p[10]), i + (p[9] + p[11]))
    } else {
        (r, i)
    }
}

/// Σ|ψ_k|² con la misma agrupación por pares que `pair_sum`.
#[inline(always)]
pub(crate) fn pair_sum_sq<const NC: usize>(p: &[f32]) -> f32 {
    let e = |k: usize| p[2 * k] * p[2 * k] + p[2 * k + 1] * p[2 * k + 1];
    let s = (e(0) + e(1)) + (e(2) + e(3));
    if NC == 6 {
        s + (e(4) + e(5))
    } else {
        s
    }
}

impl QuantumSpacetimeUniverse {
    /// Paso 1: E_eff = E/(1 + E/E_max) de todas las celdas, antes de la moneda (que conserva E).
    pub(crate) fn compute_e_eff<const NC: usize>(&mut self) {
        let n = self.n;
        let stride = 2 * NC;
        if self.e_eff.len() < n || self.buffer_read.len() < n.saturating_mul(stride) {
            return;
        }
        if !self.e_max.is_finite() || self.e_max <= 0.0 {
            self.e_eff[..n].fill(0.0);
            return;
        }
        let psi = &self.buffer_read;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            const _: () = assert!(core::mem::size_of::<[f32; 4]>() == 16);
            let inv = 1.0 / self.e_max;
            let v_one = f32x4_splat(1.0);
            let v_zero = f32x4_splat(0.0);
            let v_emax = f32x4_splat(self.e_max);
            let v_inv = f32x4_splat(inv);
            let v_cap = f32x4_splat((1.0e12_f32 * self.e_max).min(1.0e34));
            let mut i = 0usize;
            let out_ptr = self.e_eff.as_mut_ptr();
            while i + 4 <= n {
                let e0 = pair_sum_sq::<NC>(&psi[i * stride..(i + 1) * stride]);
                let e1 = pair_sum_sq::<NC>(&psi[(i + 1) * stride..(i + 2) * stride]);
                let e2 = pair_sum_sq::<NC>(&psi[(i + 2) * stride..(i + 3) * stride]);
                let e3 = pair_sum_sq::<NC>(&psi[(i + 3) * stride..(i + 4) * stride]);
                let ev = f32x4(e0, e1, e2, e3);
                // `f32x4_le` devuelve falso en NaN y en +Inf o e > 1e12*e_max:
                // enmascarar NaN explícitamente a 0.0 para coincidir con `e_eff_sat` escalar.
                let is_nan = f32x4_ne(ev, ev);
                let in_range = f32x4_le(ev, v_cap);
                let ev_pos = f32x4_max(ev, v_zero);
                let ev_safe = v128_bitselect(ev_pos, v_zero, in_range);
                let raw = f32x4_div(ev_safe, f32x4_add(v_one, f32x4_mul(ev_safe, v_inv)));
                let eff = v128_bitselect(v_zero, v128_bitselect(raw, v_emax, in_range), is_nan);
                // SAFETY: arriba se comprobó `self.e_eff.len() >= n` y `i + 4 <= n`, por lo que `out_ptr.add(i)`
                // apunta a 4 `f32` (16 bytes) escribibles; en wasm32+simd128 `v128_store` admite alineación de 1 byte.
                unsafe { v128_store(out_ptr.add(i) as *mut v128, eff) };
                i += 4;
            }
            while i < n {
                let e = pair_sum_sq::<NC>(&psi[i * stride..(i + 1) * stride]);
                self.e_eff[i] = e_eff_sat(e, self.e_max);
                i += 1;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let e_max = self.e_max;
            for (i, out) in self.e_eff.iter_mut().enumerate().take(n) {
                let e = pair_sum_sq::<NC>(&psi[i * stride..(i + 1) * stride]);
                *out = e_eff_sat(e, e_max);
            }
        }
    }

    /// Frecuencia no lineal de la celda i: g·[(1 − α)·E_eff + α·⟨E_eff⟩_vecinos] (§2.2).
    #[inline(always)]
    pub(crate) fn omega_nl_at<const NC: usize>(&self, x: usize, y: usize, z: usize) -> f32 {
        let i = self.idx(x, y, z);
        let own = self.e_eff[i];
        if self.alpha == 0.0 {
            return self.g * own;
        }
        let (w, h, d) = (self.w, self.h, self.d);
        let xm = if x == 0 { w - 1 } else { x - 1 };
        let xp = if x + 1 == w { 0 } else { x + 1 };
        let ym = if y == 0 { h - 1 } else { y - 1 };
        let yp = if y + 1 == h { 0 } else { y + 1 };
        let mut nb = self.e_eff[self.idx(xm, y, z)]
            + self.e_eff[self.idx(xp, y, z)]
            + self.e_eff[self.idx(x, ym, z)]
            + self.e_eff[self.idx(x, yp, z)];
        if NC == 6 {
            let zm = if z == 0 { d - 1 } else { z - 1 };
            let zp = if z + 1 == d { 0 } else { z + 1 };
            nb += self.e_eff[self.idx(x, y, zm)] + self.e_eff[self.idx(x, y, zp)];
        }
        self.g * ((1.0 - self.alpha) * own + self.alpha * nb / NC as f32)
    }

    /// Paso 2: moneda + fase (o reflexión en las celdas de muro), in situ sobre `buffer_read`.
    pub(crate) fn coin_phase_pass<const NC: usize>(&mut self) {
        let stride = 2 * NC;
        let (w, h, d) = (self.w, self.h, self.d);
        let (cm, sm) = (self.cos_m, self.sin_m);
        let f = 2.0 / NC as f32;
        let gamma_phi = self.gravity_phase_active();
        let gam = if gamma_phi { self.grav.gamma_eff() } else { 0.0 };

        #[inline(always)]
        fn apply_cell<const NC: usize>(p: &mut [f32], cm: f32, sm: f32, f: f32, ct: f32, st: f32) {
            let (sr, si) = pair_sum::<NC>(p);
            let (fsr, fsi) = (f * sr, f * si);
            let dr = cm * ct + sm * st;
            let di = sm * ct - cm * st;
            let br = sm * (fsi * ct - fsr * st);
            let bi = sm * (-fsr * ct - fsi * st);
            for k in 0..NC {
                let re = p[2 * k];
                let im = p[2 * k + 1];
                p[2 * k] = dr * re - di * im + br;
                p[2 * k + 1] = di * re + dr * im + bi;
            }
        }

        #[inline(always)]
        fn reflect_wall<const NC: usize>(p: &mut [f32]) {
            // Reflexión perfecta: N↔S, W↔E, F↔B (una permutación unitaria).
            for pair in 0..NC / 2 {
                let a = 4 * pair;
                p.swap(a, a + 2);
                p.swap(a + 1, a + 3);
            }
        }

        let g = self.g;
        let alpha = self.alpha;
        let alpha_zero = alpha == 0.0;
        let has_walls = self.has_walls;
        let has_pot = self.has_potential;
        if self.e_eff.len() < self.n
            || (has_pot && self.potential.len() < self.n)
            || self.buffer_read.len() < self.n.saturating_mul(stride)
            || (has_walls && self.wall.len() < self.n)
        {
            return;
        }

        // Ruta SIMD vertical (4 celdas contiguas en paralelo): vectoriza omega_nl, potential y
        // fast_cos_sin_x4 en cada bloque de 4 celdas sin muros (incluso si hay muros en otras partes de la malla).
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if w >= 6 && (!has_pot || self.potential.len() >= self.n) {
            use core::arch::wasm32::*;
            let g_v = f32x4_splat(g);
            let c_own = f32x4_splat(g * (1.0 - alpha));
            let c_nb = f32x4_splat(g * alpha / NC as f32);
            let e_ptr = self.e_eff.as_ptr();
            let pot_ptr = if has_pot { self.potential.as_ptr() } else { core::ptr::null() };
            for z in 0..d {
                let zm = if z == 0 { d - 1 } else { z - 1 };
                let zp = if z + 1 == d { 0 } else { z + 1 };
                for y in 0..h {
                    let ym = if y == 0 { h - 1 } else { y - 1 };
                    let yp = if y + 1 == h { 0 } else { y + 1 };
                    let row = (z * h + y) * w;
                    let row_ym = (z * h + ym) * w;
                    let row_yp = (z * h + yp) * w;
                    let row_zm = (zm * h + y) * w;
                    let row_zp = (zp * h + y) * w;
                    // Borde izquierdo x = 0
                    if has_walls && self.wall[row] != 0 {
                        reflect_wall::<NC>(&mut self.buffer_read[row * stride..(row + 1) * stride]);
                    } else {
                        let mut wnl = self.omega_nl_at::<NC>(0, y, z);
                        if gamma_phi {
                            wnl += gam * self.phi_total(row);
                        }
                        let theta = if has_pot { self.potential[row] - wnl } else { -wnl };
                        let (ct, st) = fast_cos_sin(theta);
                        apply_cell::<NC>(&mut self.buffer_read[row * stride..(row + 1) * stride], cm, sm, f, ct, st);
                    }
                    // Interior x = 1..w-1 en bloques de 4 celdas
                    let mut x = 1usize;
                    while x + 4 < w {
                        let i = row + x;
                        let block_has_wall = has_walls
                            && (self.wall[i] | self.wall[i + 1] | self.wall[i + 2] | self.wall[i + 3]) != 0;
                        if block_has_wall {
                            for k in 0..4 {
                                let ci = i + k;
                                let cx = x + k;
                                let b = ci * stride;
                                if self.wall[ci] != 0 {
                                    reflect_wall::<NC>(&mut self.buffer_read[b..b + stride]);
                                    continue;
                                }
                                let own = self.e_eff[ci];
                                let mut wnl = if alpha_zero {
                                    g * own
                                } else {
                                    let mut nb = self.e_eff[ci - 1]
                                        + self.e_eff[ci + 1]
                                        + self.e_eff[row_ym + cx]
                                        + self.e_eff[row_yp + cx];
                                    if NC == 6 {
                                        nb += self.e_eff[row_zm + cx] + self.e_eff[row_zp + cx];
                                    }
                                    g * ((1.0 - alpha) * own + alpha * nb / NC as f32)
                                };
                                if gamma_phi {
                                    wnl += gam * self.phi_total(ci);
                                }
                                let theta = if has_pot { self.potential[ci] - wnl } else { -wnl };
                                let (ct, st) = fast_cos_sin(theta);
                                apply_cell::<NC>(&mut self.buffer_read[b..b + stride], cm, sm, f, ct, st);
                            }
                            x += 4;
                            continue;
                        }
                        // SAFETY: `1 <= x` y `x + 4 <= w - 1`, por lo que `i - 1 >= row` e `i + 5 <= row + w <= self.n`;
                        // todos los desplazamientos (`i`, `i-1`, `i+1`, `row_ym+x`, `row_yp+x`, `row_zm+x`, `row_zp+x`)
                        // tienen al menos 4 `f32` válidos dentro de `self.e_eff`/`self.potential` (comprobados arriba).
                        // En wasm32+simd128 `v128_load` admite punteros sin alineación de 16 bytes.
                        let own = unsafe { v128_load(e_ptr.add(i) as *const v128) };
                        let mut wnl = if alpha_zero {
                            f32x4_mul(g_v, own)
                        } else {
                            // SAFETY: mismos límites verificados arriba para `e_ptr` y `row_{ym,yp,zm,zp} + x + 4 <= self.n`.
                            let (xm, xp, ym_v, yp_v) = unsafe {
                                (
                                    v128_load(e_ptr.add(i - 1) as *const v128),
                                    v128_load(e_ptr.add(i + 1) as *const v128),
                                    v128_load(e_ptr.add(row_ym + x) as *const v128),
                                    v128_load(e_ptr.add(row_yp + x) as *const v128),
                                )
                            };
                            let mut nb = f32x4_add(f32x4_add(xm, xp), f32x4_add(ym_v, yp_v));
                            if NC == 6 {
                                // SAFETY: en 3D `row_zm + x + 4 <= self.n` y `row_zp + x + 4 <= self.n`.
                                let (zm_v, zp_v) = unsafe {
                                    (
                                        v128_load(e_ptr.add(row_zm + x) as *const v128),
                                        v128_load(e_ptr.add(row_zp + x) as *const v128),
                                    )
                                };
                                nb = f32x4_add(nb, f32x4_add(zm_v, zp_v));
                            }
                            f32x4_add(f32x4_mul(c_own, own), f32x4_mul(c_nb, nb))
                        };
                        if gamma_phi {
                            let pv = f32x4(
                                self.phi_total(i),
                                self.phi_total(i + 1),
                                self.phi_total(i + 2),
                                self.phi_total(i + 3),
                            );
                            wnl = f32x4_add(wnl, f32x4_mul(f32x4_splat(gam), pv));
                        }
                        let theta = if has_pot {
                            // SAFETY: `self.potential.len() >= self.n` e `i + 4 <= self.n` (comprobado arriba).
                            let pot_v = unsafe { v128_load(pot_ptr.add(i) as *const v128) };
                            f32x4_sub(pot_v, wnl)
                        } else {
                            f32x4_neg(wnl)
                        };
                        let (ctv, stv) = crate::util::fast_cos_sin_x4(theta);
                        let mut ct_arr = [0.0f32; 4];
                        let mut st_arr = [0.0f32; 4];
                        const _: () = assert!(core::mem::size_of::<[f32; 4]>() == 16);
                        // SAFETY: `ct_arr` y `st_arr` son `[f32; 4]` (16 bytes verificados por `const` assert).
                        unsafe {
                            v128_store(ct_arr.as_mut_ptr() as *mut v128, ctv);
                            v128_store(st_arr.as_mut_ptr() as *mut v128, stv);
                        }
                        for k in 0..4 {
                            let b = (i + k) * stride;
                            apply_cell::<NC>(&mut self.buffer_read[b..b + stride], cm, sm, f, ct_arr[k], st_arr[k]);
                        }
                        x += 4;
                    }
                    // Resto de la fila (incluye borde derecho x = w - 1)
                    while x < w {
                        let i = row + x;
                        let b = i * stride;
                        if has_walls && self.wall[i] != 0 {
                            reflect_wall::<NC>(&mut self.buffer_read[b..b + stride]);
                        } else {
                            let mut wnl = self.omega_nl_at::<NC>(x, y, z);
                            if gamma_phi {
                                wnl += gam * self.phi_total(i);
                            }
                            let theta = if has_pot { self.potential[i] - wnl } else { -wnl };
                            let (ct, st) = fast_cos_sin(theta);
                            apply_cell::<NC>(&mut self.buffer_read[b..b + stride], cm, sm, f, ct, st);
                        }
                        x += 1;
                    }
                }
            }
            return;
        }

        for z in 0..d {
            let zm = if z == 0 { d - 1 } else { z - 1 };
            let zp = if z + 1 == d { 0 } else { z + 1 };
            for y in 0..h {
                let ym = if y == 0 { h - 1 } else { y - 1 };
                let yp = if y + 1 == h { 0 } else { y + 1 };
                let row = (z * h + y) * w;
                let row_ym = (z * h + ym) * w;
                let row_yp = (z * h + yp) * w;
                let row_zm = (zm * h + y) * w;
                let row_zp = (zp * h + y) * w;

                let mut step_x = |x: usize, xm_i: usize, xp_i: usize| {
                    let i = row + x;
                    let b = i * stride;
                    if has_walls && self.wall[i] != 0 {
                        reflect_wall::<NC>(&mut self.buffer_read[b..b + stride]);
                        return;
                    }
                    let own = self.e_eff[i];
                    let mut wnl = if alpha_zero {
                        g * own
                    } else {
                        let mut nb = self.e_eff[xm_i]
                            + self.e_eff[xp_i]
                            + self.e_eff[row_ym + x]
                            + self.e_eff[row_yp + x];
                        if NC == 6 {
                            nb += self.e_eff[row_zm + x] + self.e_eff[row_zp + x];
                        }
                        g * ((1.0 - alpha) * own + alpha * nb / NC as f32)
                    };
                    if gamma_phi {
                        wnl += gam * self.phi_total(i);
                    }
                    let theta = if has_pot { self.potential[i] - wnl } else { -wnl };
                    // ψ ← e^{−iθ}·C(m)·ψ
                    let (ct, st) = fast_cos_sin(theta);
                    apply_cell::<NC>(&mut self.buffer_read[b..b + stride], cm, sm, f, ct, st);
                };

                // Borde izquierdo x = 0
                step_x(0, row + w - 1, row + usize::from(w > 1));
                // Interior sin ramas x = 1..w - 1
                for x in 1..w.saturating_sub(1) {
                    step_x(x, row + x - 1, row + x + 1);
                }
                // Borde derecho x = w - 1
                if w > 1 {
                    step_x(w - 1, row + w - 2, row);
                }
            }
        }
    }

    /// Paso 3: desplazamiento *gather* de `buffer_read` a `buffer_write` y `swap`.
    /// Con el tope activo, apunta en la lista de trabajo las celdas que lo superan.
    pub(crate) fn shift_pass<const NC: usize>(&mut self) {
        let stride = 2 * NC;
        let (w, h, d) = (self.w, self.h, self.d);
        let cap = self.e_cap;
        let cap_hi = cap * (1.0 + CAP_TOLERANCE);
        let cap_active = cap > 0.0 && cap_hi.is_finite() && self.ensure_cap_buffers();
        let has_walls = self.has_walls;
        self.cap_stack.clear();
        {
            let src = &self.buffer_read;
            let dst = &mut self.buffer_write;
            let wall = &self.wall;
            let cap_stack = &mut self.cap_stack;
            let cap_flag = &mut self.cap_flag;
            for z in 0..d {
                let zm = if z == 0 { d - 1 } else { z - 1 };
                let zp = if z + 1 == d { 0 } else { z + 1 };
                for y in 0..h {
                    let ym = if y == 0 { h - 1 } else { y - 1 };
                    let yp = if y + 1 == h { 0 } else { y + 1 };
                    let row = (z * h + y) * w;
                    let row_ym = (z * h + ym) * w;
                    let row_yp = (z * h + yp) * w;
                    let row_zm = (zm * h + y) * w;
                    let row_zp = (zp * h + y) * w;

                    let mut shift_x = |x: usize, xm: usize, xp: usize| {
                        let i = row + x;
                        let b = i * stride;
                        // N(0) ← (x, y+1); S(1) ← (x, y−1); W(2) ← (x+1, y); E(3) ← (x−1, y)
                        let sn = (row_yp + x) * stride;
                        let ss = (row_ym + x) * stride + 2;
                        let sw = (row + xp) * stride + 4;
                        let se = (row + xm) * stride + 6;
                        dst[b] = src[sn];
                        dst[b + 1] = src[sn + 1];
                        dst[b + 2] = src[ss];
                        dst[b + 3] = src[ss + 1];
                        dst[b + 4] = src[sw];
                        dst[b + 5] = src[sw + 1];
                        dst[b + 6] = src[se];
                        dst[b + 7] = src[se + 1];
                        if NC == 6 {
                            // F(4) ← (x, y, z+1); B(5) ← (x, y, z−1)
                            let sf = (row_zp + x) * stride + 8;
                            let sb = (row_zm + x) * stride + 10;
                            dst[b + 8] = src[sf];
                            dst[b + 9] = src[sf + 1];
                            dst[b + 10] = src[sb];
                            dst[b + 11] = src[sb + 1];
                        }
                        if cap_active && !(has_walls && wall[i] != 0) {
                            let e = pair_sum_sq::<NC>(&dst[b..b + stride]);
                            if e > cap_hi && cap_stack.try_reserve(1).is_ok() {
                                cap_stack.push_back(i as u32);
                                cap_flag[i] = 1;
                            }
                        }
                    };

                    shift_x(0, w - 1, usize::from(w > 1));
                    for x in 1..w.saturating_sub(1) {
                        shift_x(x, x - 1, x + 1);
                    }
                    if w > 1 {
                        shift_x(w - 1, w - 2, 0);
                    }
                }
            }
        }
        std::mem::swap(&mut self.buffer_read, &mut self.buffer_write);
    }

    /// Copia la celda i a la sombra f64 del tope la primera vez que el reparto la toca.
    /// Devuelve `false` si `cap_touched_list` no pudo reservar memoria (evitando aborto OOM en WASM).
    #[inline(always)]
    fn cap_touch(&mut self, i: usize, stride: usize) -> bool {
        if self.cap_touched[i] == 0 {
            if self.cap_touched_list.try_reserve(1).is_err() {
                return false;
            }
            self.cap_touched[i] = 1;
            self.cap_touched_list.push(i as u32);
            let b = i * stride;
            for (dst, &src) in self.cap_shadow[b..b + stride].iter_mut().zip(&self.buffer_read[b..b + stride]) {
                *dst = src as f64;
            }
        }
        true
    }

    #[inline(always)]
    fn shadow_energy(&self, i: usize, stride: usize) -> f64 {
        let b = i * stride;
        let mut e = 0.0f64;
        for &v in &self.cap_shadow[b..b + stride] {
            e += v * v;
        }
        e
    }

    /// Reserva los búferes auxiliares del tope (`cap_flag`, `cap_touched`, colas) bajo demanda.
    pub(crate) fn ensure_cap_buffers(&mut self) -> bool {
        let n = self.n;
        if self.cap_flag.len() < n {
            let Some(v) = crate::util::try_alloc_vec(n, 0u8) else {
                self.release_cap_buffers();
                self.set_message("Memoria insuficiente para asignar los búferes del tope de capacidad.");
                return false;
            };
            self.cap_flag = v;
        }
        if self.cap_touched.len() < n {
            let Some(v) = crate::util::try_alloc_vec(n, 0u8) else {
                self.release_cap_buffers();
                self.set_message("Memoria insuficiente para asignar los búferes del tope de capacidad.");
                return false;
            };
            self.cap_touched = v;
        }
        let init_cap = n.min(256);
        if self.cap_stack.capacity() < init_cap && self.cap_stack.try_reserve(init_cap - self.cap_stack.len()).is_err() {
            self.release_cap_buffers();
            self.set_message("Memoria insuficiente para asignar los búferes del tope de capacidad.");
            return false;
        }
        if self.cap_touched_list.capacity() < init_cap
            && self.cap_touched_list.try_reserve(init_cap - self.cap_touched_list.len()).is_err()
        {
            self.release_cap_buffers();
            self.set_message("Memoria insuficiente para asignar los búferes del tope de capacidad.");
            return false;
        }
        true
    }

    /// Reserva la sombra f64 y los búferes auxiliares del tope con comprobación de presupuesto y OOM.
    pub(crate) fn ensure_cap_shadow(&mut self) -> bool {
        let Some(len) = self.n.checked_mul(2).and_then(|v| v.checked_mul(self.nc_max)) else {
            self.release_cap_buffers();
            self.set_message("Malla demasiado grande para el tope de capacidad.");
            return false;
        };
        // Incluye `cap_shadow` + `cap_flag` + `cap_touched` + peor caso de `cap_stack` y `cap_touched_list`.
        let aux_bytes = self
            .n
            .checked_mul(2 + 2 * std::mem::size_of::<u32>());
        let est = len
            .checked_mul(std::mem::size_of::<f64>())
            .and_then(|b| b.checked_add(aux_bytes?));
        if !self.check_mode_budget(est, "el tope de capacidad") {
            self.release_cap_buffers();
            return false;
        }
        if !self.ensure_cap_buffers() {
            return false;
        }
        if self.cap_shadow.len() < len {
            self.cap_shadow = Vec::new();
            let Some(v) = crate::util::try_alloc_vec(len, 0.0f64) else {
                self.release_cap_buffers();
                self.set_message("Memoria insuficiente para asignar la sombra del tope de capacidad.");
                return false;
            };
            self.cap_shadow = v;
        }
        true
    }

    /// Libera la memoria reservada para el tope (`cap_shadow` y colas) al desactivarlo.
    pub(crate) fn release_cap_buffers(&mut self) {
        self.cap_shadow = Vec::new();
        self.cap_flag = Vec::new();
        self.cap_touched = Vec::new();
        self.cap_touched_list = Vec::new();
        self.cap_stack = std::collections::VecDeque::new();
        self.cap_last_iters = 0;
    }

    /// Paso 4: tope absoluto E_cap (§2.5). Una celda que lo supera conserva E_cap y reparte el
    /// exceso a partes iguales entre sus vecinas que no son muro, reescalando amplitudes (las
    /// fases se mantienen y la norma total se conserva). Con U(1) dinámico, cada reparto se
    /// anota como corriente en el enlace por el que pasa.
    ///
    /// El reparto se hace en f64 sobre una copia sombra de las celdas que toca y se redondea a
    /// f32 una sola vez al final: en f32 las transferencias pequeñas no son representables, se
    /// pierden o se duplican al redondear y el montón de arena no converge.
    pub(crate) fn capacity_pass<const NC: usize>(&mut self) {
        if self.e_cap <= 0.0 || !self.e_cap.is_finite() || self.cap_stack.is_empty() {
            self.cap_last_iters = 0;
            return;
        }
        let cap = self.e_cap as f64;
        // Tolerancia relativa (excesos del orden del redondeo no se reparten). Cola FIFO: rondas.
        let cap_hi = cap * (1.0 + CAP_TOLERANCE as f64);
        if !cap_hi.is_finite() || cap_hi <= 0.0 {
            if self.cap_flag.len() >= self.n {
                for &c in &self.cap_stack {
                    self.cap_flag[c as usize] = 0;
                }
            }
            self.cap_stack.clear();
            self.cap_last_iters = 0;
            return;
        }
        if !self.ensure_cap_shadow() {
            if self.cap_flag.len() >= self.n {
                for &c in &self.cap_stack {
                    self.cap_flag[c as usize] = 0;
                }
            }
            self.cap_stack.clear();
            self.cap_last_iters = 0;
            return;
        }
        let stride = 2 * NC;
        let (w, h, d) = (self.w, self.h, self.d);
        let mut iters = 0usize;
        #[cfg(target_arch = "wasm32")]
        let mut iter_limit = self.cap_max_iters.min(8_000);
        #[cfg(not(target_arch = "wasm32"))]
        let mut iter_limit = self.cap_max_iters;
        let book_u1 = self.u1_books_capacity();
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        while let Some(ci) = self.cap_stack.pop_front() {
            let i = ci as usize;
            self.cap_flag[i] = 0;
            if has_walls && self.wall[i] != 0 {
                continue;
            }
            if !self.cap_touch(i, stride) {
                for &c in &self.cap_stack {
                    self.cap_flag[c as usize] = 0;
                }
                self.cap_stack.clear();
                break;
            }
            let e = self.shadow_energy(i, stride);
            if !e.is_finite() || e <= cap_hi {
                continue;
            }
            iters += 1;
            // Si tras 2000 iteraciones el tope resulta inalcanzable por debajo de la densidad media
            // (o atrapado en una bolsa cerrada con muros cuya media excede cap_hi), acotar el reparto
            // para evitar DoS de 200 000 iteraciones por paso.
            if iters == 2000 {
                let mut total_energy = 0.0f64;
                let mut n_open = 0usize;
                for cell in 0..self.n {
                    if has_walls && self.wall[cell] != 0 {
                        continue;
                    }
                    n_open += 1;
                    let cb = cell * stride;
                    let mut ce = 0.0f64;
                    for &v in &self.buffer_read[cb..cb + stride] {
                        let vf = v as f64;
                        ce += vf * vf;
                    }
                    total_energy += ce;
                }
                // Si el total supera el máximo admisible en toda la malla o si hay muros y el subconjunto
                // tocado forma una bolsa cerrada topológicamente (sin vecinos abiertos fuera de la cola)
                // cuya energía supera cap_hi por celda, cortar en 2000 para evitar DoS.
                let touched_open = self.cap_touched_list.len();
                let mut touched_energy = 0.0f64;
                let mut is_closed_pocket = false;
                if has_walls && touched_open > 0 {
                    is_closed_pocket = true;
                    for &tc in &self.cap_touched_list {
                        let cell = tc as usize;
                        touched_energy += self.shadow_energy(cell, stride);
                        if is_closed_pocket {
                            let cx = cell % w;
                            let cy = (cell / w) % h;
                            let cz = cell / (w * h);
                            let mut nbs = [0usize; 6];
                            nbs[0] = self.idx(cx, if cy == 0 { h - 1 } else { cy - 1 }, cz);
                            nbs[1] = self.idx(cx, if cy + 1 == h { 0 } else { cy + 1 }, cz);
                            nbs[2] = self.idx(if cx == 0 { w - 1 } else { cx - 1 }, cy, cz);
                            nbs[3] = self.idx(if cx + 1 == w { 0 } else { cx + 1 }, cy, cz);
                            if NC == 6 {
                                nbs[4] = self.idx(cx, cy, if cz == 0 { d - 1 } else { cz - 1 });
                                nbs[5] = self.idx(cx, cy, if cz + 1 == d { 0 } else { cz + 1 });
                            }
                            for &nb in &nbs[..NC] {
                                if nb != cell && self.wall[nb] == 0 && self.cap_touched[nb] == 0 {
                                    is_closed_pocket = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if !total_energy.is_finite()
                    || total_energy > (n_open as f64) * cap_hi
                    || (is_closed_pocket && (!touched_energy.is_finite() || touched_energy > (touched_open as f64) * cap_hi))
                {
                    iter_limit = 1999;
                }
            }
            if iters > iter_limit {
                // Corte de seguridad: vacía la lista sin perder norma.
                for &c in &self.cap_stack {
                    self.cap_flag[c as usize] = 0;
                }
                self.cap_stack.clear();
                break;
            }
            let x = i % w;
            let y = (i / w) % h;
            let z = i / (w * h);
            let mut nbrs = [0usize; 6];
            let mut axis_dir = [(0usize, 0i32); 6];
            nbrs[0] = self.idx(x, if y == 0 { h - 1 } else { y - 1 }, z);
            axis_dir[0] = (1, -1);
            nbrs[1] = self.idx(x, if y + 1 == h { 0 } else { y + 1 }, z);
            axis_dir[1] = (1, 1);
            nbrs[2] = self.idx(if x == 0 { w - 1 } else { x - 1 }, y, z);
            axis_dir[2] = (0, -1);
            nbrs[3] = self.idx(if x + 1 == w { 0 } else { x + 1 }, y, z);
            axis_dir[3] = (0, 1);
            if NC == 6 {
                nbrs[4] = self.idx(x, y, if z == 0 { d - 1 } else { z - 1 });
                axis_dir[4] = (2, -1);
                nbrs[5] = self.idx(x, y, if z + 1 == d { 0 } else { z + 1 });
                axis_dir[5] = (2, 1);
            }
            // Tocar primero todas las vecinas válidas y excluir vecinas con energía no finita (±Inf/NaN)
            // para evitar `(+Inf + share) / +Inf = NaN` (P1-3) y conservar la norma si falla `try_reserve`.
            let mut nbr_ok = [false; 6];
            let mut nbr_e = [0.0f64; 6];
            let mut count = 0usize;
            let mut touch_ok = true;
            for k in 0..NC {
                let j = nbrs[k];
                if j == i || (has_walls && self.wall[j] != 0) {
                    continue;
                }
                if !self.cap_touch(j, stride) {
                    touch_ok = false;
                    break;
                }
                let ej = self.shadow_energy(j, stride);
                if ej.is_finite() {
                    nbr_ok[k] = true;
                    nbr_e[k] = ej;
                    count += 1;
                }
            }
            if !touch_ok {
                for &c in &self.cap_stack {
                    self.cap_flag[c as usize] = 0;
                }
                self.cap_stack.clear();
                break;
            }
            if count == 0 {
                continue;
            }
            let share = (e - cap) / count as f64;
            // Reescala la celda a E_cap.
            let sc = (cap / e).sqrt();
            let b = i * stride;
            for v in &mut self.cap_shadow[b..b + stride] {
                *v *= sc;
            }
            for k in 0..NC {
                if !nbr_ok[k] {
                    continue;
                }
                let j = nbrs[k];
                let (axis, dir) = axis_dir[k];
                let ej = nbr_e[k];
                let bj = j * stride;
                if ej > 1e-30 * cap {
                    let s = ((ej + share) / ej).sqrt();
                    if s.is_finite() {
                        for v in &mut self.cap_shadow[bj..bj + stride] {
                            *v *= s;
                        }
                    }
                } else {
                    // Vecina vacía: recibe el espinor de la celda que reparte con energía `ej + share`.
                    let s = ((ej + share) / cap).sqrt();
                    if s.is_finite() {
                        for c in 0..stride {
                            self.cap_shadow[bj + c] = self.cap_shadow[b + c] * s;
                        }
                    }
                }
                if book_u1 {
                    self.book_capacity_current(i, j, axis, dir, share);
                }
                if ej + share > cap_hi && self.cap_flag[j] == 0 && self.cap_stack.try_reserve(1).is_ok() {
                    self.cap_flag[j] = 1;
                    self.cap_stack.push_back(j as u32);
                }
            }
        }
        // Devuelve las celdas tocadas a f32 (un único redondeo por celda), evitando +Inf y saneando NaN (P1-3).
        let list = std::mem::take(&mut self.cap_touched_list);
        for &c in &list {
            let i = c as usize;
            let b = i * stride;
            for (dst, &src) in self.buffer_read[b..b + stride].iter_mut().zip(&self.cap_shadow[b..b + stride]) {
                let v = src as f32;
                *dst = if v.is_finite() {
                    v
                } else if v.is_nan() {
                    0.0
                } else {
                    v.clamp(-f32::MAX, f32::MAX)
                };
            }
            self.cap_touched[i] = 0;
        }
        self.cap_touched_list = list;
        self.cap_touched_list.clear();
        // Evitar que una cascada puntual retenga permanentemente 8–16 MiB en `cap_stack`/`cap_touched_list` (P2-10).
        const CAP_RETAIN: usize = 4096;
        if self.cap_stack.is_empty() && self.cap_stack.capacity() > CAP_RETAIN {
            self.cap_stack.shrink_to(CAP_RETAIN);
        }
        if self.cap_touched_list.is_empty() && self.cap_touched_list.capacity() > CAP_RETAIN {
            self.cap_touched_list.shrink_to(CAP_RETAIN);
        }
        if iters > 0 {
            self.cap_steps_active += 1;
        }
        self.cap_last_iters = iters as u32;
    }

    /// Un paso completo del escenario materia/vórtices: Moneda → Vibración → Desplazamiento → Capacidad.
    pub(crate) fn grover_step<const NC: usize>(&mut self) {
        self.compute_e_eff::<NC>();
        self.coin_phase_pass::<NC>();
        if self.e_cap > 0.0 {
            self.ensure_cap_buffers();
        }
        if self.u1_active() {
            self.u1_matter_step::<NC>();
        } else {
            self.shift_pass::<NC>();
        }
        self.capacity_pass::<NC>();
        self.after_matter_step();
        self.t = self.t.wrapping_add(1);
        self.theta_ref = crate::util::wrap_angle(self.theta_ref + self.mass as f64);
    }
}
