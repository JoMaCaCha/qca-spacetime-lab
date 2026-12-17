//! El fermión de Weyl y el teorema de Nielsen–Ninomiya (§2.17 y §3.14): el operador de Floquet
//! F(k) = a₀ − i·a·σ ∈ SU(2) de las tres variantes, sus nodos (a = 0) con su quiralidad, el
//! número de arrollamiento W₃ (el grado de F: T³ → S³) y la rama quiral en un campo B.
//! La quiralidad neta en cada cuasi-energía es W₃, que vale 0 en la zona completa: el compañero de
//! cada nodo está en la misma cuasi-energía. Un Weyl sin pareja solo aparece en media zona
//! (Higashikawa et al.), que no es un subespacio local.

use crate::fftn::wavenumber;
use crate::linalg::{m2_dag, m2_id, m2_mul, m2_trace, orthonormalize_columns, M2};
use crate::rng::SplitMix64;
use crate::spinor::{cx, M4};
use crate::sun::C;
use crate::util::wrap_angle;
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

#[inline(always)]
fn m2_of(m: &M4) -> M2 {
    [m[0][0], m[0][1], m[1][0], m[1][1]]
}

impl QuantumSpacetimeUniverse {
    /// Un paso de la caminata de Weyl en 2×2 (`crate::linalg::M2`) sin multiplicar matrices 4×4.
    #[inline]
    fn weyl_step_m2(&self, parity: usize, k: [f64; 3]) -> M2 {
        let mut u = m2_id();
        for (s, sub) in self.sw.seq[parity].iter().enumerate() {
            u = m2_mul(&m2_of(&self.sw.mat_in[parity][s]), &u);
            let (sn, cs) = k[sub.axis].sin_cos();
            let ep = cx(cs, -sn);
            let em = cx(cs, sn);
            let phase = |sg: i8| match sg {
                1 => ep,
                -1 => em,
                _ => cx(1.0, 0.0),
            };
            let d0 = phase(sub.sign[0]);
            let d1 = phase(sub.sign[1]);
            u[0] *= d0;
            u[1] *= d0;
            u[2] *= d1;
            u[3] *= d1;
        }
        m2_mul(&m2_of(&self.sw.mat_out[parity]), &u)
    }

    /// F(k) del período de la caminata de Weyl (1 paso con el orden fijo y los bombeos; 2 con el
    /// orden alternado), calculado directamente en 2×2.
    pub(crate) fn weyl_f(&self, k: [f64; 3]) -> M2 {
        if self.sw.alternating() {
            let a = self.weyl_step_m2(0, k);
            let b = self.weyl_step_m2(1, k);
            m2_mul(&b, &a)
        } else {
            self.weyl_step_m2(0, k)
        }
    }

    /// (a₀, a₁, a₂, a₃) de F = a₀ − i·a·σ.
    pub(crate) fn weyl_a(&self, k: [f64; 3]) -> [f64; 4] {
        let f = self.weyl_f(k);
        // F = [[a₀ − ia₃, −a₂ − ia₁], [a₂ − ia₁, a₀ + ia₃]]
        [
            0.5 * (f[0].re + f[3].re),
            -0.5 * (f[2].im + f[1].im),
            0.5 * (f[2].re - f[1].re),
            0.5 * (f[3].im - f[0].im),
        ]
    }

    /// det(∂a/∂k) por diferencias centradas.
    pub(crate) fn weyl_det_da(&self, k: [f64; 3]) -> f64 {
        let h = 1e-6;
        let mut j = [[0.0f64; 3]; 3];
        for c in 0..3 {
            let mut kp = k;
            kp[c] += h;
            let mut km = k;
            km[c] -= h;
            let (ap, am) = (self.weyl_a(kp), self.weyl_a(km));
            for r in 0..3 {
                j[r][c] = (ap[r + 1] - am[r + 1]) / (2.0 * h);
            }
        }
        j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0])
    }

    /// W₃ = −(1/24π²)∫ε^{ijk}·Tr(R_iR_jR_k), R_i = F†∂_iF, con la regla del punto medio en una malla
    /// de n³ (n/2 planos en k_z con `half`, la media zona |k_z| < π/2) y R_i por diferencias centradas.
    pub(crate) fn weyl_w3(&self, n: usize, half: bool) -> f64 {
        let dk = 2.0 * PI / n as f64;
        let h = 1e-5;
        let inv2h = 0.5 / h;
        let nz = if half { n / 2 } else { n };
        let z0 = if half { -0.5 * PI } else { -PI };
        let mut acc = 0.0;
        for iz in 0..nz {
            for iy in 0..n {
                for ix in 0..n {
                    let k = [-PI + (ix as f64 + 0.5) * dk, -PI + (iy as f64 + 0.5) * dk, z0 + (iz as f64 + 0.5) * dk];
                    let f = self.weyl_f(k);
                    let fd = m2_dag(&f);
                    let mut r = [[cx(0.0, 0.0); 4]; 3];
                    for (c, rc) in r.iter_mut().enumerate() {
                        let mut kp = k;
                        kp[c] += h;
                        let mut km = k;
                        km[c] -= h;
                        let (fp, fm) = (self.weyl_f(kp), self.weyl_f(km));
                        let d: M2 = [
                            (fp[0] - fm[0]) * inv2h,
                            (fp[1] - fm[1]) * inv2h,
                            (fp[2] - fm[2]) * inv2h,
                            (fp[3] - fm[3]) * inv2h,
                        ];
                        *rc = m2_mul(&fd, &d);
                    }
                    let xyz = m2_trace(&m2_mul(&r[0], &m2_mul(&r[1], &r[2])));
                    let xzy = m2_trace(&m2_mul(&r[0], &m2_mul(&r[2], &r[1])));
                    acc += 3.0 * (xyz - xzy).re;
                }
            }
        }
        -acc * dk * dk * dk / (24.0 * PI * PI)
    }

    /// Resuelve a(k) = 0 por Newton desde k₀ (Jacobiano por diferencias); None si no converge.
    fn weyl_newton(&self, mut k: [f64; 3]) -> Option<[f64; 3]> {
        let h = 1e-7;
        for _ in 0..60 {
            let a = self.weyl_a(k);
            let nrm = (a[1] * a[1] + a[2] * a[2] + a[3] * a[3]).sqrt();
            if nrm < 1e-13 {
                return Some(k);
            }
            let mut j = [[0.0f64; 3]; 3];
            for c in 0..3 {
                let mut kp = k;
                kp[c] += h;
                let mut km = k;
                km[c] -= h;
                let (ap, am) = (self.weyl_a(kp), self.weyl_a(km));
                for r in 0..3 {
                    j[r][c] = (ap[r + 1] - am[r + 1]) / (2.0 * h);
                }
            }
            let det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
            if det.abs() < 1e-10 {
                return None;
            }
            let dx = crate::util::solve3(j, [-a[1], -a[2], -a[3]]);
            let step = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
            let s = if step > 0.5 { 0.5 / step } else { 1.0 };
            for c in 0..3 {
                k[c] = wrap_angle(k[c] + s * dx[c]);
            }
        }
        None
    }

    /// Paquete del escenario Weyl 3D (orden fijo o bombeos) filtrado sobre la rama quiral de un nodo
    /// en el campo B uniforme actual (§3.14): cada componente k_z del gaussiano se filtra con el
    /// operador magnético 2D en ese k_z, Σ_t h_t·e^{iε_c t}·F^t, con h_t = sin(w·t)/(πt) por una ventana
    /// de Hann en |t| ≤ T: deja la parte con |ε − ε_c| < w, con ε_c = χ·(k_z − k_z,nodo).
    /// Devuelve el paquete filtrado (con la norma de `set_packet_norm`) y la fracción de la norma
    /// del gaussiano que se lleva la rama.
    pub(crate) fn weyl_filtered_packet(&mut self, c0: [f64; 3], sigma: f64, knode: [f64; 3], chirality: i32, half_width: f64, t_max: usize) -> (Vec<f64>, f64) {
        let (w, h, d) = (self.w, self.h, self.d);
        let plane = w * h;
        let raw = self.sw_build_packet(crate::spinor::SpinorPacketSpec {
            c0,
            sigma: [sigma; 3],
            k0: knode,
            band: 1,
            colour: [cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0)],
            project: false,
            amount: 1.0,
        });
        let namp = 2;
        let Some(raw_need) = self.n.checked_mul(2 * namp) else {
            return (Vec::new(), 0.0);
        };
        if raw.len() < raw_need {
            return (Vec::new(), 0.0);
        }
        // FFT en z de cada (x, y, componente) sobre un único búfer plano contiguo (sin `plane*namp` reservas)
        let fwd = crate::fftn::plan_fft_forward_f64(d);
        let inv = crate::fftn::plan_fft_inverse_f64(d);
        let Some(spec_len) = plane.checked_mul(namp).and_then(|pn| pn.checked_mul(d)) else {
            return (Vec::new(), 0.0);
        };
        let Some(buf_len) = plane.checked_mul(2 * namp) else {
            return (Vec::new(), 0.0);
        };
        // Estimación completa: `raw` (2*namp*n f64) + `spec` (namp*n C) + `out` (2*namp*n f64) +
        // 4 búferes 2D de trabajo + universo auxiliar 2D (~12 * buf_len f64).
        let est_weyl = spec_len
            .checked_mul(std::mem::size_of::<C>())
            .and_then(|b| b.checked_add(raw_need.checked_mul(2 * std::mem::size_of::<f64>())?))
            .and_then(|b| b.checked_add(buf_len.checked_mul(16 * std::mem::size_of::<f64>())?));
        if !self.check_mode_budget(est_weyl, "el filtro de rama quiral de Weyl") {
            return (Vec::new(), 0.0);
        }
        let Some(mut spec) = crate::util::try_alloc_vec(spec_len, cx(0.0, 0.0)) else {
            self.set_message("Memoria insuficiente para el filtro de rama quiral de Weyl.");
            return (Vec::new(), 0.0);
        };
        let fft_sc_len = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
        let Some(mut fft_sc) = crate::util::try_alloc_vec(fft_sc_len, cx(0.0, 0.0)) else {
            self.set_message("Memoria insuficiente para el filtro de rama quiral de Weyl.");
            return (Vec::new(), 0.0);
        };
        for p in 0..plane {
            for c in 0..namp {
                let base = (p * namp + c) * d;
                let line = &mut spec[base..base + d];
                for (z, slot) in line.iter_mut().enumerate() {
                    let i = z * plane + p;
                    *slot = cx(raw[i * 2 * namp + 2 * c], raw[i * 2 * namp + 2 * c + 1]);
                }
                fwd.process_with_scratch(line, &mut fft_sc);
            }
        }
        // `raw` ya no se vuelve a leer: liberarlo reduce en ~33 % el pico de RAM del filtro.
        drop(raw);
        // universo auxiliar 2D (corte con k_z fijo) con el mismo campo
        let mut aux = QuantumSpacetimeUniverse::new(w, h, 1, self.mass, 0.0, 1.0);
        aux.set_scenario(3);
        if !aux.sw.active || aux.sw.psi.len() < buf_len {
            self.set_message("Memoria insuficiente para el filtro de rama quiral de Weyl.");
            return (Vec::new(), 0.0);
        }
        aux.sw.variant = self.sw.variant;
        aux.sw.rebuild();
        if self.em.mode != 0 && self.em.a.len() >= self.dim * self.n {
            aux.em.mode = 1;
            aux.em.q = self.em.q;
            if !aux.ensure_em_buffers() || aux.em.a.len() < 2 * plane {
                return (Vec::new(), 0.0);
            }
            for a in 0..2 {
                for p in 0..plane {
                    aux.em.a[a * plane + p] = self.em.a[a * self.n + p];
                }
            }
            aux.em.invalidate_phases();
            if !aux.sw_refresh_phases() {
                return (Vec::new(), 0.0);
            }
        }
        let ht: Vec<f64> = (0..=t_max)
            .map(|t| {
                let s = if t == 0 { half_width / PI } else { (half_width * t as f64).sin() / (PI * t as f64) };
                s * 0.5 * (1.0 + (PI * t as f64 / (t_max as f64 + 1.0)).cos())
            })
            .collect();
        let (Some(mut tmp), Some(mut psi), Some(mut acc), Some(mut f)) = (
            crate::util::try_alloc_vec(buf_len, 0.0f64),
            crate::util::try_alloc_vec(buf_len, 0.0f64),
            crate::util::try_alloc_vec(buf_len, 0.0f64),
            crate::util::try_alloc_vec(buf_len, 0.0f64),
        ) else {
            self.set_message("Memoria insuficiente para el filtro de rama quiral de Weyl.");
            return (Vec::new(), 0.0);
        };
        for (j, kz) in (0..d).map(|j| wavenumber(j, d)).enumerate() {
            let eps_c = chirality as f64 * wrap_angle(kz - knode[2]);
            aux.sw.kz = kz;
            let mut nonzero = false;
            for p in 0..plane {
                for c in 0..namp {
                    let v = spec[(p * namp + c) * d + j];
                    let re = v.re;
                    let im = v.im;
                    psi[p * 2 * namp + 2 * c] = re;
                    psi[p * 2 * namp + 2 * c + 1] = im;
                    if re.abs() >= 1e-300 || im.abs() >= 1e-300 {
                        nonzero = true;
                    }
                }
            }
            if !nonzero {
                continue;
            }
            let h0 = ht[0];
            for (dst, &src) in acc.iter_mut().zip(&psi) {
                *dst = src * h0;
            }
            for dir in [1i32, -1] {
                f.copy_from_slice(&psi);
                for (t, &ht_t) in ht.iter().enumerate().skip(1) {
                    if dir > 0 {
                        aux.sw_step_buffer(&mut f, &mut tmp, 0);
                    } else {
                        aux.sw_step_back_buffer(&mut f, &mut tmp, 0);
                    }
                    let ph = Complex::from_polar(ht_t, eps_c * dir as f64 * t as f64);
                    for q in 0..plane * namp {
                        let v = cx(f[2 * q], f[2 * q + 1]) * ph;
                        acc[2 * q] += v.re;
                        acc[2 * q + 1] += v.im;
                    }
                }
            }
            for p in 0..plane {
                for c in 0..namp {
                    spec[(p * namp + c) * d + j] = cx(acc[p * 2 * namp + 2 * c], acc[p * 2 * namp + 2 * c + 1]);
                }
            }
        }
        let Some(out_len) = self.n.checked_mul(2 * namp) else {
            return (Vec::new(), 0.0);
        };
        let Some(mut out) = crate::util::try_alloc_vec(out_len, 0.0f64) else {
            self.set_message("Memoria insuficiente para el filtro de rama quiral de Weyl.");
            return (Vec::new(), 0.0);
        };
        for p in 0..plane {
            for c in 0..namp {
                let base = (p * namp + c) * d;
                let line = &mut spec[base..base + d];
                inv.process_with_scratch(line, &mut fft_sc);
                for (z, val) in line.iter().enumerate() {
                    let i = z * plane + p;
                    out[i * 2 * namp + 2 * c] = val.re;
                    out[i * 2 * namp + 2 * c + 1] = val.im;
                }
            }
        }
        let nrm: f64 = out.iter().map(|v| v * v).sum();
        let s = if nrm > 0.0 { (self.packet_norm / nrm).sqrt() } else { 0.0 };
        for v in out.iter_mut() {
            *v *= s;
        }
        // la FFT de rustfft no normaliza: ida y vuelta multiplican por D
        (out, nrm / (d * d) as f64)
    }
}

impl QuantumSpacetimeUniverse {
    /// W₃ de la variante de Weyl actual (§3.14): malla de n³ (n par), en la zona completa o en la
    /// media zona |k_z| < π/2.
    pub fn weyl_winding(&self, grid: u32, half_zone: bool) -> f64 {
        if !self.sw.weyl {
            return f64::NAN;
        }
        self.weyl_w3((grid.clamp(4, 128) as usize) & !1, half_zone)
    }

    /// Nodos de F (a = 0) en la zona cúbica, por Newton desde `seeds` semillas aleatorias,
    /// deduplicados módulo 2π: n × 5 valores [k_x, k_y, k_z, sector (0 o π), quiralidad]. La
    /// quiralidad es el signo de det(∂a/∂k), invertido en los nodos π. Los nodos con det ≈ 0 (los
    /// planos degenerados en π de los bombeos) no se listan.
    pub fn weyl_nodes(&self, seeds: u32, seed: u32) -> Vec<f64> {
        if !self.sw.weyl {
            return Vec::new();
        }
        let seeds = seeds.min(4096);
        let mut rng = SplitMix64::new(seed as u64 ^ 0x9E3779B9);
        let mut found: Vec<[f64; 5]> = Vec::new();
        for _ in 0..seeds {
            let k0 = [PI * (2.0 * rng.next_f64() - 1.0), PI * (2.0 * rng.next_f64() - 1.0), PI * (2.0 * rng.next_f64() - 1.0)];
            if let Some(k) = self.weyl_newton(k0) {
                let det = self.weyl_det_da(k);
                if det.abs() < 1e-6 {
                    continue;
                }
                let a0 = self.weyl_a(k)[0];
                let sector = if a0 > 0.0 { 0.0 } else { PI };
                let chir = if a0 > 0.0 { det.signum() } else { -det.signum() };
                let dup = found.iter().any(|f| (0..3).all(|c| wrap_angle(f[c] - k[c]).abs() < 1e-6));
                if !dup {
                    found.push([wrap_angle(k[0]), wrap_angle(k[1]), wrap_angle(k[2]), sector, chir]);
                }
            }
        }
        found.sort_by(|a, b| {
            a[3].total_cmp(&b[3])
                .then_with(|| a[4].total_cmp(&b[4]))
                .then_with(|| a[0].total_cmp(&b[0]))
                .then_with(|| a[1].total_cmp(&b[1]))
                .then_with(|| a[2].total_cmp(&b[2]))
        });
        found.into_iter().flatten().collect()
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Escenario Weyl 3D (orden fijo o bombeos, con B uniforme): paquete gaussiano isótropo de
    /// anchura σ con portadora en el nodo (k_x, k_y, k_z), filtrado sobre la rama quiral de
    /// quiralidad χ (ventana |ε − ε_c| < half_width, T = steps pasos a cada lado). Usa el espín de
    /// `set_packet_spin` y la norma de `set_packet_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_weyl_chiral_packet(&mut self, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, chirality: i32, half_width: f32, steps: u32) {
        self.message.clear();
        if !self.sw.active || !self.sw.weyl || self.dim != 3 || self.sw.variant == 1 || self.ncol != 1 {
            self.set_message("El filtro de la rama quiral necesita el escenario Weyl 3D U(1) con orden fijo o bombeos.");
            return;
        }
        if ![x, y, z, sigma, kx, ky, kz, half_width].iter().all(|v| v.is_finite()) || sigma <= 0.0 || half_width <= 0.0 {
            return;
        }
        #[cfg(target_arch = "wasm32")]
        let max_steps: u32 = ((25_000_000usize / self.n.max(1)).clamp(8, 2_000)) as u32;
        #[cfg(not(target_arch = "wasm32"))]
        let max_steps: u32 = ((200_000_000usize / self.n.max(1)).clamp(8, 20_000)) as u32;
        let chir = if chirality < 0 { -1 } else { 1 };
        let c0 = [x as f64, y as f64, z as f64];
        let (b, _) = self.weyl_filtered_packet(c0, sigma as f64, [kx as f64, ky as f64, kz as f64], chir, half_width as f64, steps.clamp(8, max_steps) as usize);
        if b.len() != self.sw.psi.len() {
            return;
        }
        self.sw_add_buffer(b, c0);
    }

    /// Fracción de la norma de un gaussiano (sin proyectar, con el espín de `set_packet_spin`) que
    /// se lleva la rama quiral del nodo dado, con el mismo filtro que `inject_weyl_chiral_packet`.
    #[allow(clippy::too_many_arguments)]
    pub fn weyl_chiral_fraction(&mut self, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, chirality: i32, half_width: f32, steps: u32) -> f64 {
        if !self.sw.active || !self.sw.weyl || self.dim != 3 || self.sw.variant == 1 || self.ncol != 1 {
            return f64::NAN;
        }
        if ![x, y, z, sigma, kx, ky, kz, half_width].iter().all(|v| v.is_finite()) || sigma <= 0.0 || half_width <= 0.0 {
            return f64::NAN;
        }
        #[cfg(target_arch = "wasm32")]
        let max_steps: u32 = ((25_000_000usize / self.n.max(1)).clamp(8, 2_000)) as u32;
        #[cfg(not(target_arch = "wasm32"))]
        let max_steps: u32 = ((200_000_000usize / self.n.max(1)).clamp(8, 20_000)) as u32;
        let chir = if chirality < 0 { -1 } else { 1 };
        let c0 = [x as f64, y as f64, z as f64];
        self.weyl_filtered_packet(c0, sigma as f64, [kx as f64, ky as f64, kz as f64], chir, half_width as f64, steps.clamp(8, max_steps) as usize).1
    }
}

#[inline]
fn weyl_max_n2() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        320
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        1024
    }
}

/// Presupuesto de iteraciones para `weyl_adiabatic_branch` proporcional al coste cúbico `n2^3`
/// de cada diagonalización densa `eig(n2 × n2)`.
#[inline]
pub(crate) fn weyl_adiabatic_max_iters(n2: usize, is_wasm: bool) -> usize {
    if is_wasm {
        let n2_u64 = (n2 as u64).max(1);
        let n2_cubed = n2_u64.saturating_mul(n2_u64).saturating_mul(n2_u64).max(1);
        (4_000_000_000u64 / n2_cubed).clamp(8, 2_000) as usize
    } else {
        20_000
    }
}

impl QuantumSpacetimeUniverse {
    /// Rama adiabática exacta del escenario Weyl en 2D (k_z fijo, con el campo estático actual): se
    /// diagonaliza el operador del corte en k_z creciente y se sigue el estado por máximo solapamiento
    /// con el anterior (proyectado sobre el grupo de autovectores degenerados), empezando por el
    /// autovalor más cercano a eps0. El paso empieza en dk y se divide entre 2 (hasta dk/32) cuando
    /// el solapamiento baja de 0,98, que es lo que pasa junto a los cruces. Devuelve
    /// [k_z, ε, solapamiento] por punto aceptado. Cada punto cuesta una diagonalización de 2N × 2N.
    pub fn weyl_adiabatic_branch(&mut self, kz0: f32, kz1: f32, dk: f32, eps0: f32) -> Vec<f64> {
        if !self.sw.weyl || self.dim != 2 || self.sw.variant == 1 || self.ncol != 1 {
            return Vec::new();
        }
        if !(kz0.is_finite() && kz1.is_finite() && dk.is_finite() && eps0.is_finite()) {
            return Vec::new();
        }
        let Some(n2) = self.n.checked_mul(2) else {
            return Vec::new();
        };
        let max_n2 = weyl_max_n2();
        if n2 == 0 || n2 > max_n2 || n2.checked_mul(n2).is_none() {
            return Vec::new();
        }
        let saved = self.sw.kz;
        if self.em.mode != 0 && !self.sw_refresh_phases() {
            return Vec::new();
        }
        let (Some(mut tmp), Some(mut v)) = (
            crate::util::try_alloc_vec(2 * n2, 0.0f64),
            crate::util::try_alloc_vec(2 * n2, 0.0f64),
        ) else {
            return Vec::new();
        };
        let mut spectrum = |u: &mut QuantumSpacetimeUniverse, kz: f64| -> Option<crate::linalg::Eigen> {
            u.sw.kz = kz;
            let mut a = crate::util::try_alloc_vec(n2 * n2, cx(0.0, 0.0))?;
            for col in 0..n2 {
                v.fill(0.0);
                v[2 * col] = 1.0;
                u.sw_step_buffer(&mut v, &mut tmp, 0);
                for row in 0..n2 {
                    a[row * n2 + col] = cx(v[2 * row], v[2 * row + 1]);
                }
            }
            Some(crate::linalg::eig(a, n2))
        };
        // proyección de p sobre el grupo degenerado del autovalor i: (vector normalizado, |proyección|)
        let project = |e: &crate::linalg::Eigen, i: usize, p: &[C]| -> (Vec<C>, f64) {
            let li = e.values[i];
            let deg_count = e.values.iter().filter(|&&lj| (lj - li).norm() <= 1e-6).count();
            if deg_count <= 1 {
                let vi = &e.vectors[i];
                let ov: C = vi.iter().zip(p.iter()).map(|(x, y)| x.conj() * y).sum();
                let nn = ov.norm();
                if nn <= 1e-300 || !nn.is_finite() {
                    return (p.to_vec(), 0.0);
                }
                let ph = ov / nn;
                return (vi.iter().map(|&c| c * ph).collect(), nn);
            }
            let raw: Vec<Vec<C>> = (0..e.values.len())
                .filter(|&j| (e.values[j] - li).norm() <= 1e-6)
                .map(|j| e.vectors[j].clone())
                .collect();
            let basis = orthonormalize_columns(&raw, 1e-8);
            if basis.is_empty() {
                return (p.to_vec(), 0.0);
            }
            let mut proj = vec![cx(0.0, 0.0); p.len()];
            for b in &basis {
                let ov: C = b.iter().zip(p.iter()).map(|(x, y)| x.conj() * y).sum();
                for (pp, bb) in proj.iter_mut().zip(b.iter()) {
                    *pp += ov * bb;
                }
            }
            let nn: f64 = proj.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
            if nn <= 1e-300 || !nn.is_finite() {
                return (p.to_vec(), 0.0);
            }
            for c in &mut proj {
                *c /= nn;
            }
            (proj, nn)
        };
        let mut out = Vec::new();
        let k_lim = 4.0 * std::f64::consts::PI;
        let (k0, k1) = ((kz0 as f64).clamp(-k_lim, k_lim), (kz1 as f64).clamp(-k_lim, k_lim));
        let Some(e) = spectrum(self, k0) else {
            self.sw.kz = saved;
            return out;
        };
        if e.values.len() != n2 || e.vectors.len() != n2 || e.vectors.iter().any(|v| v.len() != n2) {
            self.sw.kz = saved;
            return out;
        }
        let Some(i0) = (0..n2).min_by(|&i, &j| {
            wrap_angle(-e.values[i].arg() - eps0 as f64)
                .abs()
                .total_cmp(&wrap_angle(-e.values[j].arg() - eps0 as f64).abs())
        }) else {
            self.sw.kz = saved;
            return out;
        };
        let mut prev = e.vectors[i0].clone();
        out.extend([k0, -e.values[i0].arg(), 1.0]);
        let (dk, dir) = ((dk as f64).abs().max(1e-4), if k1 >= k0 { 1.0 } else { -1.0 });
        let mut kz = k0;
        let mut h = dk;
        let mut iters = 0usize;
        let max_iters = weyl_adiabatic_max_iters(n2, cfg!(target_arch = "wasm32"));
        while (k1 - kz) * dir > 1e-9 && iters < max_iters {
            iters += 1;
            let step = h.min((k1 - kz).abs());
            let Some(e) = spectrum(self, kz + dir * step) else {
                break;
            };
            if e.values.len() != n2 || e.vectors.len() != n2 || e.vectors.iter().any(|v| v.len() != n2) {
                break;
            }
            // Agrupar autovalores degenerados antes de elegir la rama de máximo solapamiento
            let mut visited = vec![false; n2];
            let mut best_rep = 0usize;
            let mut best_v = prev.clone();
            let mut best_ov = -1.0f64;
            for i in 0..n2 {
                if visited[i] {
                    continue;
                }
                let li = e.values[i];
                for (j, slot) in visited.iter_mut().enumerate().take(n2).skip(i) {
                    if (e.values[j] - li).norm() <= 1e-6 {
                        *slot = true;
                    }
                }
                let (cand_v, cand_ov) = project(&e, i, &prev);
                if cand_ov > best_ov {
                    best_ov = cand_ov;
                    best_rep = i;
                    best_v = cand_v;
                }
            }
            if best_ov < 0.98 && step > dk / 32.0 {
                h = 0.5 * step;
                continue;
            }
            kz += dir * step;
            out.extend([kz, -e.values[best_rep].arg(), best_ov]);
            prev = best_v;
            h = (2.0 * h).min(dk);
        }
        self.sw.kz = saved;
        out
    }

    /// Bombeo E ∥ B en el escenario Weyl 2D (§3.14): el estado de la rama quiral en kz0 (el
    /// autovector del corte más cercano a ε = kz0) evoluciona con k_z(t) = kz0 + rate·t. Cada
    /// `every` pasos se guardan [k_z, ε, v_z], con ε = −arg⟨ψ|F(k_z)|ψ⟩ (la cuasi-energía
    /// instantánea) y v_z el flujo exacto del subpaso z (la velocidad media).
    pub fn weyl_pump_run(&mut self, kz0: f32, rate: f32, steps: u32, every: u32) -> Vec<f64> {
        if !self.sw.weyl || self.dim != 2 || self.sw.variant == 1 || self.ncol != 1 {
            return Vec::new();
        }
        if !(kz0.is_finite() && rate.is_finite()) {
            return Vec::new();
        }
        let Some(n2) = self.n.checked_mul(2) else {
            return Vec::new();
        };
        if n2 == 0 || n2 > weyl_max_n2() || n2.checked_mul(n2).is_none() || self.sw.psi.len() < 2 * n2 {
            return Vec::new();
        }
        let saved_kz = self.sw.kz;
        let saved_track = self.sw.track_flux;
        #[cfg(target_arch = "wasm32")]
        let steps = steps.min(20_000);
        #[cfg(not(target_arch = "wasm32"))]
        let steps = steps.min(200_000);
        if self.em.mode != 0 && !self.sw_refresh_phases() {
            return Vec::new();
        }
        self.sw.kz = kz0 as f64;
        let (Some(mut tmp), Some(mut v), Some(mut a)) = (
            crate::util::try_alloc_vec(2 * n2, 0.0f64),
            crate::util::try_alloc_vec(2 * n2, 0.0f64),
            crate::util::try_alloc_vec(n2 * n2, cx(0.0, 0.0)),
        ) else {
            self.sw.kz = saved_kz;
            self.sw.track_flux = saved_track;
            return Vec::new();
        };
        for col in 0..n2 {
            v.fill(0.0);
            v[2 * col] = 1.0;
            self.sw_step_buffer(&mut v, &mut tmp, 0);
            for row in 0..n2 {
                a[row * n2 + col] = cx(v[2 * row], v[2 * row + 1]);
            }
        }
        let e = crate::linalg::eig(a, n2);
        if e.values.len() != n2 || e.vectors.len() != n2 || e.vectors.iter().any(|v| v.len() != n2) {
            self.sw.kz = saved_kz;
            self.sw.track_flux = saved_track;
            return Vec::new();
        }
        let Some(i0) = (0..n2).min_by(|&i, &j| {
            wrap_angle(-e.values[i].arg() - kz0 as f64)
                .abs()
                .total_cmp(&wrap_angle(-e.values[j].arg() - kz0 as f64).abs())
        }) else {
            self.sw.kz = saved_kz;
            self.sw.track_flux = saved_track;
            return Vec::new();
        };
        self.sw.parts.clear();
        self.sw.part_centers.clear();
        for (k, c) in e.vectors[i0].iter().enumerate() {
            self.sw.psi[2 * k] = c.re;
            self.sw.psi[2 * k + 1] = c.im;
        }
        self.sw.flux = [0.0; 3];
        self.sw.track_flux = true;
        let mut out = Vec::new();
        let ev = every.max(1);
        for t in 0..=steps {
            let kz = kz0 as f64 + rate as f64 * t as f64;
            self.sw.kz = kz;
            let sample_eps = if t.is_multiple_of(ev) {
                Some(self.spinor_matter_energy())
            } else {
                None
            };
            if t < steps {
                self.step();
            } else if sample_eps.is_some() {
                // Medir el flujo z instantáneo en kz(steps) sin invocar self.step() ni mutar
                // subsistemas externos (em, autocorr, grav, steps_total, parts).
                let saved_psi = self.sw.psi.clone();
                let saved_defer = self.sw.defer_mirror;
                let saved_t = self.t;
                let saved_em_j = if self.em.mode == 2 && self.ncol == 1 {
                    Some(self.em.j.clone())
                } else {
                    None
                };
                let saved_ym_j = if self.em.mode == 2 && self.ncol > 1 {
                    Some(self.ym.j.clone())
                } else {
                    None
                };
                self.sw.defer_mirror = true;
                self.spinor_step();
                self.sw.psi = saved_psi;
                self.sw.defer_mirror = saved_defer;
                self.t = saved_t;
                if let Some(j) = saved_em_j {
                    self.em.j = j;
                }
                if let Some(j) = saved_ym_j {
                    self.ym.j = j;
                }
            }
            if let Some(eps) = sample_eps {
                out.extend([kz, eps, self.sw.flux[2]]);
            }
        }
        self.sw.kz = saved_kz;
        self.sw.track_flux = saved_track;
        self.sw_mirror();
        out
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Anchura en el eje: √⟨(x − x̄)²⟩ con x̄ la media circular (marginal 1D O(L) sin asignar O(N)).
    pub fn spinor_width(&self, axis: u32) -> f64 {
        if !self.sw.active {
            return 0.0;
        }
        let a = (axis as usize).min(2);
        let l_len = [self.w, self.h, self.d][a];
        if l_len == 0 {
            return 0.0;
        }
        let l = l_len as f64;
        let mut marg = vec![0.0f64; l_len];
        let mut tot = 0.0;
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let di = self.sw_density(i);
            marg[[x, y, z][a]] += di;
            tot += di;
        }
        if tot <= 0.0 || !tot.is_finite() {
            return 0.0;
        }
        let (mut cs, mut sn) = (0.0, 0.0);
        let step = 2.0 * PI / l;
        for (k, &mk) in marg.iter().enumerate() {
            if mk == 0.0 {
                continue;
            }
            let (s_th, c_th) = (step * k as f64).sin_cos();
            cs += mk * c_th;
            sn += mk * s_th;
        }
        let c = sn.atan2(cs) * l / (2.0 * PI);
        let mut acc = 0.0;
        for (k, &mk) in marg.iter().enumerate() {
            if mk == 0.0 {
                continue;
            }
            let dx = crate::util::min_image(k as f64 - c, l);
            acc += mk * dx * dx;
        }
        (acc / tot).sqrt()
    }

    /// Versión sin estado (segura para Web Worker) de `weyl_nodes`: evalúa nodos de la variante indicada.
    pub fn weyl_nodes_for(&self, variant: u32, seeds: u32, seed: u32) -> Vec<f64> {
        let mut u = QuantumSpacetimeUniverse::new(4, 4, 1, 0.0, 0.0, 1.0);
        u.set_scenario(3);
        u.set_weyl_variant(variant);
        u.weyl_nodes(seeds, seed)
    }

    /// Versión sin estado (segura para Web Worker) de `weyl_winding`: calcula W₃ para la variante indicada.
    pub fn weyl_winding_for(&self, variant: u32, grid: u32, half_zone: bool) -> f64 {
        let mut u = QuantumSpacetimeUniverse::new(4, 4, 1, 0.0, 0.0, 1.0);
        u.set_scenario(3);
        u.set_weyl_variant(variant);
        u.weyl_winding(grid, half_zone)
    }

    /// Versión sin estado (segura para Web Worker) de la autocorrelación 2D en un corte `k_z` de Weyl.
    /// Devuelve pares `[ω, S(ω)]` como `Vec<f64>`.
    #[allow(clippy::too_many_arguments)]
    pub fn weyl_branch_autocorr_2d(&self, w: u32, h: u32, variant: u32, n_flux: i32, kz: f32, steps: u32, seed: u32) -> Vec<f64> {
        if !kz.is_finite() {
            return Vec::new();
        }
        let ww = w.clamp(4, 64) as usize;
        let hh = h.clamp(4, 64) as usize;
        let st = steps.clamp(1, (crate::spectral::AUTOCORR_MAX - 1) as u32);
        let mut u = QuantumSpacetimeUniverse::new(ww, hh, 1, 0.0, 0.0, 1.0);
        u.set_scenario(3);
        u.set_weyl_variant(variant);
        u.set_weyl_kz(kz);
        u.set_em(1, 1.0, 0.5);
        u.set_uniform_magnetic_field(n_flux);
        u.start_spinor_autocorrelation(seed, 0.0, 0.0, 0.0, 0.0, false);
        u.step_n(st);
        let nb = u.autocorrelation_spectrum() as usize;
        u.autocorr.spec.iter().take(2 * nb).map(|&v| v as f64).collect()
    }

    /// Versión sin estado (segura para Web Worker) de `weyl_adiabatic_branch` en malla 2D `w × h`.
    #[allow(clippy::too_many_arguments)]
    pub fn weyl_adiabatic_branch_2d(&self, w: u32, h: u32, variant: u32, n_flux: i32, kz0: f32, kz1: f32, dk: f32, eps0: f32) -> Vec<f64> {
        let ww = w.clamp(4, 32) as usize;
        let hh = h.clamp(4, 32) as usize;
        if ww.saturating_mul(hh).saturating_mul(2) > weyl_max_n2() {
            return Vec::new();
        }
        let mut u = QuantumSpacetimeUniverse::new(ww, hh, 1, 0.0, 0.0, 1.0);
        u.set_scenario(3);
        u.set_weyl_variant(variant);
        u.set_em(1, 1.0, 0.5);
        u.set_uniform_magnetic_field(n_flux);
        u.weyl_adiabatic_branch(kz0, kz1, dk, eps0)
    }

    /// Versión sin estado (segura para Web Worker) de `weyl_pump_run` en malla 2D `w × h`.
    #[allow(clippy::too_many_arguments)]
    pub fn weyl_pump_run_2d(&self, w: u32, h: u32, variant: u32, n_flux: i32, kz0: f32, rate: f32, steps: u32, every: u32) -> Vec<f64> {
        let ww = w.clamp(4, 32) as usize;
        let hh = h.clamp(4, 32) as usize;
        if ww.saturating_mul(hh).saturating_mul(2) > weyl_max_n2() {
            return Vec::new();
        }
        let mut u = QuantumSpacetimeUniverse::new(ww, hh, 1, 0.0, 0.0, 1.0);
        u.set_scenario(3);
        u.set_weyl_variant(variant);
        u.set_em(1, 1.0, 0.5);
        u.set_uniform_magnetic_field(n_flux);
        u.weyl_pump_run(kz0, rate, steps, every)
    }
}
