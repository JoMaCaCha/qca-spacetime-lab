//! Generaciones y mezcla en el escenario Dirac (§2.22): un índice de sabor y la matriz de masas
//! M = U·diag(m_i)·U† en el paso de masa, exp(−i·M ⊗ σ_y), sobre la caminata de Dirac 2D de §2.8
//! (en una tira de altura 1 es la caminata 1D). Un paquete creado en un sabor (el estado que produce
//! el W) es una superposición de estados de masa con frecuencias distintas: su sabor oscila. Es una
//! interferencia de una sola partícula, clásica. Con tres sabores y una fase δ, P(α → β) ≠ P(β → α):
//! viola T, con el tamaño que fija el invariante de Jarlskog.

use crate::dirac2d::{c, dirac2d_matrix, dirac2d_omega, su2_band, C64};
use crate::fftn::wavenumber;
use crate::util::min_image;
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::FRAC_1_SQRT_2;
use wasm_bindgen::prelude::*;

pub struct Flavour {
    pub active: bool,
    pub nf: usize,
    pub masses: Vec<f64>,
    /// U (nf × nf, fila mayor): columnas = estados de masa en la base de sabor.
    pub u: Vec<C64>,
    /// Matrices de masa precalculadas: `C_mass = U·diag(cos m)·U†` y `S_mass = U·diag(sin m)·U†`.
    pub c_mass: [C64; 9],
    pub s_mass: [C64; 9],
    /// ψ por celda: [sabor][componente ↑/↓].
    pub psi: Vec<C64>,
    pub tmp: Vec<C64>,
    pub norms: Vec<f64>,
}

impl Flavour {
    pub fn new() -> Self {
        Flavour {
            active: false,
            nf: 0,
            masses: Vec::new(),
            u: Vec::new(),
            c_mass: [c(0.0, 0.0); 9],
            s_mass: [c(0.0, 0.0); 9],
            psi: Vec::new(),
            tmp: Vec::new(),
            norms: vec![0.0; 3],
        }
    }
}

/// Matriz de mezcla con la parametrización estándar: 2 sabores, [[c, s], [−s, c]]; 3 sabores,
/// U = R₂₃·U₁₃(δ)·R₁₂ con los ángulos (θ₁₂, θ₂₃, θ₁₃) en ese orden.
pub fn mixing_matrix(angles: &[f64], delta: f64, nf: usize) -> Vec<C64> {
    if nf == 2 {
        let (s, co) = angles.first().copied().unwrap_or(0.0).sin_cos();
        return vec![c(co, 0.0), c(s, 0.0), c(-s, 0.0), c(co, 0.0)];
    }
    let g = |k: usize| angles.get(k).copied().unwrap_or(0.0);
    let (s12, c12) = g(0).sin_cos();
    let (s23, c23) = g(1).sin_cos();
    let (s13, c13) = g(2).sin_cos();
    let e = C64::from_polar(1.0, delta);
    let ei = C64::from_polar(1.0, -delta);
    vec![
        c(c12 * c13, 0.0),
        c(s12 * c13, 0.0),
        ei * s13,
        c(-s12 * c23, 0.0) - e * (c12 * s23 * s13),
        c(c12 * c23, 0.0) - e * (s12 * s23 * s13),
        c(s23 * c13, 0.0),
        c(s12 * s23, 0.0) - e * (c12 * c23 * s13),
        c(-c12 * s23, 0.0) - e * (s12 * c23 * s13),
        c(c23 * c13, 0.0),
    ]
}

impl QuantumSpacetimeUniverse {
    /// Un paso: T_x (↑ de x − 1, ↓ de x + 1), H, el salto en y, H, y el paso de masa con mezcla
    /// (U†, la rotación exp(−i·m_k·σ_y) de cada estado de masa, U).
    pub(crate) fn flavour_step(&mut self) {
        let (w, h) = (self.w, self.h);
        let nf = self.fl.nf;
        let n = w * h;
        let s = FRAC_1_SQRT_2;
        let st = 2 * nf;
        let mut psi = std::mem::take(&mut self.fl.psi);
        let mut tmp = std::mem::take(&mut self.fl.tmp);
        // T_x y H
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let xm = y * w + if x == 0 { w - 1 } else { x - 1 };
                let xp = y * w + if x + 1 == w { 0 } else { x + 1 };
                for f in 0..nf {
                    let (u, d) = (psi[xm * st + 2 * f], psi[xp * st + 2 * f + 1]);
                    tmp[i * st + 2 * f] = (u + d) * s;
                    tmp[i * st + 2 * f + 1] = (u - d) * s;
                }
            }
        }
        // Borrar muros absorbentes tras T_x para evitar fugas diagonales al cruzar T_y
        if self.has_walls {
            for i in 0..n {
                if self.wall[i] != 0 {
                    tmp[i * st..(i + 1) * st].fill(c(0.0, 0.0));
                }
            }
        }
        // salto en y y H
        for y in 0..h {
            let ym = if y == 0 { h - 1 } else { y - 1 };
            let yp = if y + 1 == h { 0 } else { y + 1 };
            for x in 0..w {
                let i = y * w + x;
                for f in 0..nf {
                    let (a, b) = (tmp[(ym * w + x) * st + 2 * f], tmp[(yp * w + x) * st + 2 * f + 1]);
                    psi[i * st + 2 * f] = (a + b) * s;
                    psi[i * st + 2 * f + 1] = (a - b) * s;
                }
            }
        }
        // paso de masa: matrices precalculadas C_mass = U·diag(cos m)·U† y S_mass = U·diag(sin m)·U†
        let c_mass = self.fl.c_mass;
        let s_mass = self.fl.s_mass;
        let has_walls = self.has_walls;
        let has_v = self.has_potential;
        let mut up_in = [c(0.0, 0.0); 3];
        let mut dn_in = [c(0.0, 0.0); 3];
        for i in 0..n {
            if has_walls && self.wall[i] != 0 {
                psi[i * st..(i + 1) * st].fill(c(0.0, 0.0));
                continue;
            }
            for f in 0..nf {
                up_in[f] = psi[i * st + 2 * f];
                dn_in[f] = psi[i * st + 2 * f + 1];
            }
            let ph_v = if has_v {
                let v = self.potential[i] as f64;
                if v != 0.0 {
                    let (sv, cv) = v.sin_cos();
                    Some(c(cv, -sv))
                } else {
                    None
                }
            } else {
                None
            };
            for f in 0..nf {
                let mut out_u = c(0.0, 0.0);
                let mut out_d = c(0.0, 0.0);
                for fp in 0..nf {
                    let cm = c_mass[f * nf + fp];
                    let sm = s_mass[f * nf + fp];
                    out_u += cm * up_in[fp] - sm * dn_in[fp];
                    out_d += sm * up_in[fp] + cm * dn_in[fp];
                }
                if let Some(pv) = ph_v {
                    out_u *= pv;
                    out_d *= pv;
                }
                psi[i * st + 2 * f] = out_u;
                psi[i * st + 2 * f + 1] = out_d;
            }
        }
        self.fl.psi = psi;
        self.fl.tmp = tmp;
        self.t = self.t.wrapping_add(1);
        self.flavour_mirror();
    }

    /// Normas por sabor y la copia en f32 (suma de sabores) para el dibujo.
    pub(crate) fn flavour_mirror(&mut self) {
        let nf = self.fl.nf;
        let n = self.w * self.h;
        if self.ncol != 1 || self.buffer_read.len() < 4 * n || self.fl.psi.len() < 2 * nf * n {
            return;
        }
        let mut norms = [0.0f64; 3];
        for i in 0..n {
            let (mut a, mut b) = (c(0.0, 0.0), c(0.0, 0.0));
            for (f, norm_f) in norms.iter_mut().enumerate().take(nf) {
                let (p, q) = (self.fl.psi[i * 2 * nf + 2 * f], self.fl.psi[i * 2 * nf + 2 * f + 1]);
                *norm_f += p.norm_sqr() + q.norm_sqr();
                a += p;
                b += q;
            }
            // el dibujo del Dirac 2D lee ↑ y ↓: se le da la suma de sabores (con su norma total);
            // si hay cancelación destructiva entre sabores con e > 0, usa el sabor dominante para no pintar negro.
            let mut e = 0.0;
            let mut dom = (0.0f64, c(0.0, 0.0), c(0.0, 0.0));
            for f in 0..nf {
                let (p, q) = (self.fl.psi[i * 2 * nf + 2 * f], self.fl.psi[i * 2 * nf + 2 * f + 1]);
                let ef = p.norm_sqr() + q.norm_sqr();
                e += ef;
                if ef > dom.0 {
                    dom = (ef, p, q);
                }
            }
            let ab = a.norm_sqr() + b.norm_sqr();
            let (ua, ub, ab_eff) = if ab < 1e-24 * e && dom.0 > 0.0 {
                (dom.1, dom.2, dom.0)
            } else {
                (a, b, ab.max(1e-300))
            };
            let sc = (e / ab_eff).sqrt();
            self.buffer_read[4 * i] = (ua.re * sc) as f32;
            self.buffer_read[4 * i + 1] = (ua.im * sc) as f32;
            self.buffer_read[4 * i + 2] = (ub.re * sc) as f32;
            self.buffer_read[4 * i + 3] = (ub.im * sc) as f32;
        }
        if self.fl.norms.len() != 3 {
            self.fl.norms.resize(3, 0.0);
        }
        self.fl.norms.copy_from_slice(&norms);
    }

    /// Envolvente gaussiana en x (uniforme en y) con portadora k₀, en Fourier: ψ̂(k) por celda de x.
    fn flavour_envelope(&self, x0: f64, sigma: f64, k0: f64) -> Vec<C64> {
        let w = self.w;
        let mut env: Vec<C64> = (0..w)
            .map(|x| {
                let dx = min_image(x as f64 - x0, w as f64);
                C64::from_polar((-dx * dx / (2.0 * sigma * sigma)).exp(), k0 * dx)
            })
            .collect();
        let mut scratch = Vec::new();
        if let Some(fft) = crate::fftn::try_plan_fft_forward_f64(w) {
            let _ = crate::fftn::fft_1d_with_scratch(&fft, &mut env, &mut scratch);
        }
        env
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.22: 2 o 3 sabores en el escenario Dirac 2D, M = U·diag(m)·U† en el paso de masa, con U de
    /// la parametrización estándar (2 sabores: un ángulo; 3: θ₁₂, θ₂₃, θ₁₃ y la fase δ). Masas
    /// vacías: vuelve al Dirac de un sabor.
    pub fn set_flavour_mixing(&mut self, masses: &[f32], angles: &[f32], delta: f32) {
        self.message.clear();
        if self.scenario != 2 || self.dim != 2 || self.sw.active || self.ncol > 1 {
            self.set_message("La mezcla de sabores necesita el escenario Dirac en 2D sin color (o en una tira 1D).");
            return;
        }
        let nf = masses.len();
        if !(2..=3).contains(&nf) {
            self.fl = Flavour::new();
            self.sync_engine();
            return;
        }
        if !delta.is_finite() || !masses.iter().all(|v| v.is_finite()) || !angles.iter().all(|v| v.is_finite()) {
            return;
        }
        let est_fl = self
            .w
            .checked_mul(self.h)
            .and_then(|wh| wh.checked_mul(2 * nf))
            .and_then(|elems| elems.checked_mul(2 * std::mem::size_of::<rustfft::num_complex::Complex<f64>>()));
        if !self.check_mode_budget(est_fl, "la mezcla de sabores") {
            return;
        }
        if self.dmass.active {
            self.clear_dirac_mass();
        }
        self.conf.clear();
        if self.em.mode != 0 {
            self.em.mode = 0;
            self.em.invalidate_phases();
        }
        let ang: Vec<f64> = angles.iter().map(|a| *a as f64).collect();
        self.fl.nf = nf;
        self.fl.masses = masses.iter().map(|m| *m as f64).collect();
        self.fl.u = mixing_matrix(&ang, delta as f64, nf);
        self.fl.c_mass = [c(0.0, 0.0); 9];
        self.fl.s_mass = [c(0.0, 0.0); 9];
        let cs: Vec<(f64, f64)> = self.fl.masses.iter().map(|&m| m.sin_cos()).collect();
        for f in 0..nf {
            for fp in 0..nf {
                let mut cm = c(0.0, 0.0);
                let mut sm = c(0.0, 0.0);
                for (k, &(sk, ck)) in cs.iter().enumerate() {
                    let prod = self.fl.u[f * nf + k] * self.fl.u[fp * nf + k].conj();
                    cm += prod * ck;
                    sm += prod * sk;
                }
                self.fl.c_mass[f * nf + fp] = cm;
                self.fl.s_mass[f * nf + fp] = sm;
            }
        }
        let Some(total) = self.w.checked_mul(self.h).and_then(|wh| wh.checked_mul(2 * nf)) else {
            return;
        };
        self.fl.psi = Vec::new();
        self.fl.tmp = Vec::new();
        let (Some(psi), Some(tmp)) = (
            crate::util::try_alloc_vec(total, c(0.0, 0.0)),
            crate::util::try_alloc_vec(total, c(0.0, 0.0)),
        ) else {
            self.fl = Flavour::new();
            self.set_message("Memoria insuficiente para asignar los búferes de materia.");
            self.sync_engine();
            return;
        };
        self.fl.psi = psi;
        self.fl.tmp = tmp;
        self.fl.active = true;
        self.sync_engine();
        self.clear();
    }

    /// Paquete de la banda positiva creado en el sabor α (el estado que produce el W): en la base de
    /// masas, U*_αi por la envolvente con el autovector de la banda +1 de la masa m_i en cada k.
    /// Gaussiano en x (σ) con portadora k₀, uniforme en y. Norma 1.
    pub fn inject_flavour_packet(&mut self, x: f32, sigma: f32, k0: f32, flavour: u32) {
        if !self.fl.active || !(x.is_finite() && sigma.is_finite() && k0.is_finite()) {
            return;
        }
        let (w, h, nf) = (self.w, self.h, self.fl.nf);
        let a = (flavour as usize).min(nf - 1);
        let env = self.flavour_envelope(x as f64, (sigma as f64).max(0.5), k0 as f64);
        let Some(inv) = crate::fftn::try_plan_fft_inverse_f64(w) else {
            return;
        };
        let mut scratch = Vec::new();
        // componentes de masa en real: χ_i(x) = U*_αi·Σ_k env(k)·u_i(k)·e^{ikx}
        let mut fl = vec![vec![c(0.0, 0.0); w]; 2 * nf];
        for i in 0..nf {
            let mut up = vec![c(0.0, 0.0); w];
            let mut dn = vec![c(0.0, 0.0); w];
            for j in 0..w {
                let k = wavenumber(j, w);
                let (_, v) = su2_band(&dirac2d_matrix(self.fl.masses[i], k, 0.0), 1);
                up[j] = env[j] * v[0];
                dn[j] = env[j] * v[1];
            }
            if !crate::fftn::fft_1d_with_scratch(&inv, &mut up, &mut scratch)
                || !crate::fftn::fft_1d_with_scratch(&inv, &mut dn, &mut scratch)
            {
                return;
            }
            let ua = self.fl.u[a * nf + i].conj();
            // a la base de sabor: ψ_f = Σ_i U_fi·χ_i
            for f in 0..nf {
                let uf = self.fl.u[f * nf + i];
                for x in 0..w {
                    fl[2 * f][x] += uf * ua * up[x];
                    fl[2 * f + 1][x] += uf * ua * dn[x];
                }
            }
        }
        let mut tot = 0.0f64;
        for y in 0..h {
            for x in 0..w {
                if self.has_walls && self.wall[y * w + x] != 0 {
                    continue;
                }
                for fl_k in &fl {
                    tot += fl_k[x].norm_sqr();
                }
            }
        }
        if !tot.is_finite() || tot <= 1e-300 {
            return;
        }
        let sc = 1.0 / tot.sqrt();
        for (y, row) in self.fl.psi.chunks_exact_mut(w * 2 * nf).take(h).enumerate() {
            for (x, cell) in row.chunks_exact_mut(2 * nf).enumerate() {
                if self.has_walls && self.wall[y * w + x] != 0 {
                    continue;
                }
                for (dst, fl_k) in cell.iter_mut().zip(&fl) {
                    *dst += fl_k[x] * sc;
                }
            }
        }
        self.flavour_mirror();
    }

    /// Norma por sabor (3 valores; el tercero es 0 con dos sabores).
    pub fn flavour_norms(&self) -> Vec<f64> {
        self.fl.norms.clone()
    }
}

impl QuantumSpacetimeUniverse {
    pub fn flavour_norms_ptr(&self) -> *const f64 {
        crate::util::slice_ptr_or_null(&self.fl.norms)
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// P(α → β, t) exacta: Σ_k |env(k)|²·Σ_comp |Σ_i U_βi·U*_αi·e^{−iω_i(k)·t}·u_i(k)|², con ω_i la
    /// banda de la red de masa m_i y u_i su autovector (el mismo paquete que `inject_flavour_packet`).
    pub fn flavour_transition_exact(&self, alpha: u32, beta: u32, t: f32, sigma: f32, k0: f32) -> f64 {
        if !self.fl.active || !(t.is_finite() && sigma.is_finite() && k0.is_finite()) {
            return f64::NAN;
        }
        let (w, nf) = (self.w, self.fl.nf);
        let (a, b) = ((alpha as usize).min(nf - 1), (beta as usize).min(nf - 1));
        let env = self.flavour_envelope(0.0, (sigma as f64).max(0.5), k0 as f64);
        let (mut num, mut den) = (0.0, 0.0);
        for (j, env_j) in env.iter().enumerate().take(w) {
            let k = wavenumber(j, w);
            let wgt = env_j.norm_sqr();
            if wgt < 1e-30 {
                continue;
            }
            let mut amp = [c(0.0, 0.0); 2];
            let mut tot = 0.0;
            for i in 0..nf {
                let (_, v) = su2_band(&dirac2d_matrix(self.fl.masses[i], k, 0.0), 1);
                let om = dirac2d_omega(self.fl.masses[i], k, 0.0);
                let ph = self.fl.u[b * nf + i] * self.fl.u[a * nf + i].conj() * C64::from_polar(1.0, -om * t as f64);
                amp[0] += ph * v[0];
                amp[1] += ph * v[1];
                tot += self.fl.u[a * nf + i].norm_sqr();
            }
            num += wgt * (amp[0].norm_sqr() + amp[1].norm_sqr());
            den += wgt * tot;
        }
        num / den.max(1e-300)
    }

    /// J = Im(U_e1·U_μ2·U*_e2·U*_μ1) de la matriz de mezcla actual.
    pub fn flavour_jarlskog(&self) -> f64 {
        if self.fl.nf != 3 {
            return 0.0;
        }
        let u = &self.fl.u;
        (u[0] * u[4] * u[1].conj() * u[3].conj()).im
    }
}
