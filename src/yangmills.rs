//! Campos de Yang–Mills clásicos SU(2) y SU(3) con materia de color (§2.11) y quarks de Dirac
//! (§2.14). Teoría gauge en red de Kogut–Susskind, clásica:
//! - U_a(r) ∈ SU(N) transporta el color de r a r + â; Ẽ_a(r) ∈ ℝ^{N²−1} vive en el marco de r.
//! - Paso del campo: Ẽ_a ← Ẽ_a − q²·J_a (una vez); s veces: Ẽ^c_a ← Ẽ^c_a + (2κ/s)·Σ_b Im Tr(T^c·[P_ab + Q_ab]),
//!   U_a ← U_a·exp(−iẼ_a·T/s).
//! - Ley de Gauss: G(r) = Σ_a [Ẽ_a(r) − Ad(U_a(r−â))·Ẽ_a(r−â)] − q²·ρ(r), conservada exactamente.
//!
//! Es Yang–Mills clásico real: los gluones tienen color, interactúan entre sí y la dinámica es
//! caótica, pero **no confina** (el confinamiento es cuántico).

use crate::sun::{basis_colour, quat_conj, quat_exp_minus_i, quat_load, quat_mul, quat_reunitarize, quat_store, Algebra, Mat, Quat, C};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

pub struct YmField {
    pub n: usize,
    pub ng: usize,
    pub alg: Algebra,
    /// U por enlace: dim·N_celdas matrices N×N (2N² f64 cada una).
    pub u: Vec<f64>,
    pub e: Vec<f64>,
    pub j: Vec<f64>,
    pub force: Vec<f64>,
    pub rho_ext: Vec<f64>,
    pub g_ref: Vec<f64>,
    pub energy_density: Vec<f32>,
    pub elec_density: Vec<f32>,
    pub mag_density: Vec<f32>,
    pub sol_colour: Vec<f32>,
    pub reunit_counter: u32,
    /// Contador monotónico de revisiones de `u`/`e` para invalidar la caché de densidades de renderizado.
    pub rev: u64,
}

impl YmField {
    /// Reserva completa falible de Yang–Mills (`u`, `e`, `j`, `force`, `rho_ext`, `g_ref` y densidades).
    pub fn try_new(n: usize, dim: usize, cells: usize) -> Option<Self> {
        let mut ym = Self::try_new_minimal(n, dim, cells)?;
        let ng = ym.ng;
        let links_ng = dim.checked_mul(cells)?.checked_mul(ng)?;
        let cells_ng = cells.checked_mul(ng)?;
        ym.j = crate::util::try_alloc_vec(links_ng, 0.0f64)?;
        ym.rho_ext = crate::util::try_alloc_vec(cells_ng, 0.0f64)?;
        ym.g_ref = crate::util::try_alloc_vec(cells_ng, 0.0f64)?;
        ym.energy_density = crate::util::try_alloc_vec(cells, 0.0f32)?;
        ym.elec_density = crate::util::try_alloc_vec(cells, 0.0f32)?;
        ym.mag_density = crate::util::try_alloc_vec(cells, 0.0f32)?;
        Some(ym)
    }

    pub fn new(n: usize, dim: usize, cells: usize) -> Self {
        let mut ym = Self::new_minimal(n, dim, cells);
        let ng = ym.ng;
        ym.j = vec![0.0; dim * cells * ng];
        ym.rho_ext = vec![0.0; cells * ng];
        ym.g_ref = vec![0.0; cells * ng];
        ym.energy_density = vec![0.0; cells];
        ym.elec_density = vec![0.0; cells];
        ym.mag_density = vec![0.0; cells];
        ym
    }

    /// Reserva mínima falible de Yang–Mills (solo `u`, `e` y `force`) usando `try_alloc_vec`.
    pub fn try_new_minimal(n: usize, dim: usize, cells: usize) -> Option<Self> {
        let alg = Algebra::new(n);
        let ng = alg.ng;
        let m2 = 2usize.checked_mul(n)?.checked_mul(n)?;
        let links = dim.checked_mul(cells)?;
        let u_len = links.checked_mul(m2)?;
        let e_len = links.checked_mul(ng)?;
        let mut u = crate::util::try_alloc_vec(u_len, 0.0f64)?;
        let e = crate::util::try_alloc_vec(e_len, 0.0f64)?;
        let force = crate::util::try_alloc_vec(e_len, 0.0f64)?;
        for l in 0..links {
            for i in 0..n {
                u[l * m2 + 2 * (i * n + i)] = 1.0;
            }
        }
        Some(YmField {
            n,
            ng,
            alg,
            u,
            e,
            j: Vec::new(),
            force,
            rho_ext: Vec::new(),
            g_ref: Vec::new(),
            energy_density: Vec::new(),
            elec_density: Vec::new(),
            mag_density: Vec::new(),
            sol_colour: Vec::new(),
            reunit_counter: 0,
            rev: 0,
        })
    }

    /// Reserva mínima de Yang–Mills (solo `u`, `e` y `force`): evita duplicar `j`, `rho_ext`,
    /// `g_ref` y búferes de densidad cuando el consumidor (p. ej. Modelo Estándar o Higgs)
    /// gestiona sus propias corrientes y referencias de Gauss.
    pub fn new_minimal(n: usize, dim: usize, cells: usize) -> Self {
        let alg = Algebra::new(n);
        let ng = alg.ng;
        let m2 = 2 * n * n;
        let mut u = vec![0.0; dim * cells * m2];
        for l in 0..dim * cells {
            for i in 0..n {
                u[l * m2 + 2 * (i * n + i)] = 1.0;
            }
        }
        YmField {
            n,
            ng,
            alg,
            u,
            e: vec![0.0; dim * cells * ng],
            j: Vec::new(),
            force: vec![0.0; dim * cells * ng],
            rho_ext: Vec::new(),
            g_ref: Vec::new(),
            energy_density: Vec::new(),
            elec_density: Vec::new(),
            mag_density: Vec::new(),
            sol_colour: Vec::new(),
            reunit_counter: 0,
            rev: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn bump_rev(&mut self) {
        self.rev = self.rev.wrapping_add(1);
    }

    #[inline(always)]
    pub fn link(&self, l: usize) -> Mat {
        let m2 = 2 * self.n * self.n;
        Mat::load(self.n, &self.u[l * m2..(l + 1) * m2])
    }

    /// Lee un enlace SU(2) directamente como cuaternión compacto de 32 bytes (sin construir `Mat`).
    #[inline(always)]
    pub fn link_quat(&self, l: usize) -> Quat {
        debug_assert_eq!(self.n, 2);
        quat_load(&self.u[l * 8..l * 8 + 8])
    }

    #[inline(always)]
    pub fn set_link(&mut self, l: usize, m: &Mat) {
        let m2 = 2 * self.n * self.n;
        m.store(&mut self.u[l * m2..(l + 1) * m2]);
        self.bump_rev();
    }

    /// Restablece enlaces a U = I y pone a cero campos eléctricos, corrientes, fuerzas y densidades.
    pub(crate) fn reset_fields(&mut self, links: usize) {
        let nn = self.n;
        let m2 = 2 * nn * nn;
        if nn > 0 && self.u.len() >= links * m2 {
            for l in 0..links {
                self.u[l * m2..(l + 1) * m2].fill(0.0);
                for i in 0..nn {
                    self.u[l * m2 + 2 * (i * nn + i)] = 1.0;
                }
            }
        }
        self.e.fill(0.0);
        self.j.fill(0.0);
        self.force.fill(0.0);
        self.rho_ext.fill(0.0);
        self.g_ref.fill(0.0);
        self.energy_density.fill(0.0);
        self.elec_density.fill(0.0);
        self.mag_density.fill(0.0);
        self.reunit_counter = 0;
        self.bump_rev();
    }

    /// Incrementa el contador y reunitariza todos los enlaces cada 100 pasos (SU(2) por cuaterniones, SU(3) por Gram–Schmidt).
    pub(crate) fn reunitarize_periodic(&mut self, links: usize) {
        self.reunit_counter = self.reunit_counter.wrapping_add(1);
        if !self.reunit_counter.is_multiple_of(100) {
            return;
        }
        if self.n == 2 {
            for l in 0..links {
                let m = &mut self.u[8 * l..8 * l + 8];
                let mut q = quat_load(m);
                quat_reunitarize(&mut q);
                quat_store(&q, m);
            }
            if links > 0 {
                self.bump_rev();
            }
        } else {
            for l in 0..links {
                let mut u = self.link(l);
                u.reunitarize();
                self.set_link(l, &u);
            }
        }
    }
}

#[inline(always)]
fn cz() -> C {
    Complex::new(0.0, 0.0)
}

impl QuantumSpacetimeUniverse {
    /// Vector de color del canal k en la celda i.
    #[inline(always)]
    pub(crate) fn colour_vec(&self, i: usize, k: usize) -> [C; 3] {
        if self.sw.active {
            return self.sw_colour_vec(i, k);
        }
        let nco = self.ncol;
        let b = i * 2 * self.nc * nco + 2 * k * nco;
        if b + 2 * nco > self.buffer_read.len() {
            return [cz(); 3];
        }
        let mut v = [cz(); 3];
        for (a, slot) in v.iter_mut().enumerate().take(nco) {
            *slot = Complex::new(self.buffer_read[b + 2 * a] as f64, self.buffer_read[b + 2 * a + 1] as f64);
        }
        v
    }

    /// ρ^c(r) = Σ_k ψ_k†·T^c·ψ_k.
    pub(crate) fn colour_density(&self, i: usize, out: &mut [f64]) {
        if self.sw.active && self.sw.distinct && !self.sw.parts.is_empty() {
            self.sw_colour_density_parts(i, out);
            return;
        }
        let ng = self.ym.ng;
        for v in out.iter_mut().take(ng) {
            *v = 0.0;
        }
        let mut tmp = [0.0f64; 8];
        for k in 0..self.nc {
            let v = self.colour_vec(i, k);
            self.ym.alg.charge(&v, &mut tmp);
            for c in 0..ng {
                out[c] += tmp[c];
            }
        }
    }

    /// P_ab(r) = U_b(r)†·U_a(r+b̂)†·U_b(r+â)·U_a(r) (lazo +a, +b, −a, −b en el marco de r).
    pub(crate) fn ym_plaq_p(&self, i: usize, a: usize, b: usize) -> Mat {
        let n = self.n;
        let ia = self.nb(i, a, 1);
        let ib = self.nb(i, b, 1);
        let ua = self.ym.link(a * n + i);
        let ub = self.ym.link(b * n + i);
        let ua_b = self.ym.link(a * n + ib);
        let ub_a = self.ym.link(b * n + ia);
        ub.dag_mul(&ua_b.dag_mul(&ub_a.mul(&ua)))
    }

    /// Fuerza de Wilson F^c_a(r) = 2κ·Σ_b Im Tr(T^c·[P_ab + Q_ab]) en `force`.
    /// Recorre cada plaqueta única `(a < b)` una sola vez por celda y acumula sus cuatro aportes.
    pub(crate) fn ym_compute_force(&mut self) {
        if self.ym.n == 2 {
            self.ym_compute_force_su2();
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let ng = self.ym.ng;
        let kap2 = 2.0 * self.em.kappa;
        let mut force = std::mem::take(&mut self.ym.force);
        let need_f = dim.saturating_mul(n).saturating_mul(ng);
        if !crate::util::try_resize_vec(&mut force, need_f, 0.0) {
            self.ym.force = force;
            return;
        }
        force.fill(0.0);
        let mut tmp = [0.0f64; 8];
        for a in 0..dim {
            let a_off = a * n;
            for b in (a + 1)..dim {
                let b_off = b * n;
                for i in 0..n {
                    let ia = self.nb(i, a, 1);
                    let ib = self.nb(i, b, 1);
                    let ua = self.ym.link(a_off + i);
                    let ub = self.ym.link(b_off + i);
                    let ua_b = self.ym.link(a_off + ib);
                    let ub_a = self.ym.link(b_off + ia);
                    let a_mat = ub_a.mul(&ua);
                    let b_mat = ua_b.mul(&ub);
                    // P_ab(r) = B†·A; P_ba(r) = P_ab(r)† ⇒ Im Tr(T^c·P_ba) = −Im Tr(T^c·P_ab)
                    let p0 = b_mat.dag_mul(&a_mat);
                    self.ym.alg.im_tr(&p0, &mut tmp);
                    let oa = (a_off + i) * ng;
                    let ob = (b_off + i) * ng;
                    for (c, &tc) in tmp.iter().enumerate().take(ng) {
                        let v = kap2 * tc;
                        force[oa + c] += v;
                        force[ob + c] -= v;
                    }
                    // Q_ba(r+â)·U_b(r+â) = U_a(r)·B†·U_b(r+â)
                    let q_ba = ua.mul_dag(&b_mat).mul(&ub_a);
                    self.ym.alg.im_tr(&q_ba, &mut tmp);
                    let oba = (b_off + ia) * ng;
                    for (c, &tc) in tmp.iter().enumerate().take(ng) {
                        force[oba + c] += kap2 * tc;
                    }
                    // Q_ab(r+b̂)·U_a(r+b̂) = U_b(r)·A†·U_a(r+b̂)
                    let q_ab = ub.mul_dag(&a_mat).mul(&ua_b);
                    self.ym.alg.im_tr(&q_ab, &mut tmp);
                    let oab = (a_off + ib) * ng;
                    for (c, &tc) in tmp.iter().enumerate().take(ng) {
                        force[oab + c] += kap2 * tc;
                    }
                }
            }
        }
        self.ym.force = force;
    }

    /// La misma fuerza en SU(2), con cuaterniones de `crate::sun`, evaluando cada plaqueta `(a < b)` una vez.
    fn ym_compute_force_su2(&mut self) {
        let n = self.n;
        let dim = self.dim;
        let kap2 = 2.0 * self.em.kappa;
        let mut force = std::mem::take(&mut self.ym.force);
        let need_f = dim.saturating_mul(n).saturating_mul(3);
        if !crate::util::try_resize_vec(&mut force, need_f, 0.0) {
            self.ym.force = force;
            return;
        }
        force.fill(0.0);
        let u = &self.ym.u;
        let q = |l: usize| quat_load(&u[8 * l..8 * l + 8]);
        for a in 0..dim {
            let a_off = a * n;
            for b in (a + 1)..dim {
                let b_off = b * n;
                for i in 0..n {
                    let ia = self.nb(i, a, 1);
                    let ib = self.nb(i, b, 1);
                    let ua = q(a_off + i);
                    let ub = q(b_off + i);
                    let ua_b = q(a_off + ib);
                    let ub_a = q(b_off + ia);
                    let a_q = quat_mul(&ub_a, &ua);
                    let b_q = quat_mul(&ua_b, &ub);
                    let b_dag = quat_conj(&b_q);
                    let a_dag = quat_conj(&a_q);
                    let p0 = quat_mul(&b_dag, &a_q);
                    let oa = (a_off + i) * 3;
                    let ob = (b_off + i) * 3;
                    for c in 0..3 {
                        let v = kap2 * p0[c + 1];
                        force[oa + c] += v;
                        force[ob + c] -= v;
                    }
                    let q_ba = quat_mul(&quat_mul(&ua, &b_dag), &ub_a);
                    let oba = (b_off + ia) * 3;
                    for c in 0..3 {
                        force[oba + c] += kap2 * q_ba[c + 1];
                    }
                    let q_ab = quat_mul(&quat_mul(&ub, &a_dag), &ua_b);
                    let oab = (a_off + ib) * 3;
                    for c in 0..3 {
                        force[oab + c] += kap2 * q_ab[c + 1];
                    }
                }
            }
        }
        self.ym.force = force;
    }

    /// Subpasos del campo SU(N) (con el amortiguamiento de `set_relaxation` dentro de cada uno).
    pub(crate) fn ym_substeps(&mut self) {
        let s = self.em.substeps.max(1);
        let inv_s = 1.0 / s as f64;
        let ng = self.ym.ng;
        let links = self.dim * self.n;
        let damp = 1.0 - self.em.eta;
        for _ in 0..s {
            self.ym_compute_force();
            for (ev, &fv) in self.ym.e.iter_mut().zip(&self.ym.force).take(links * ng) {
                *ev = (*ev + inv_s * fv) * damp;
            }
            if self.ym.n == 2 {
                for l in 0..links {
                    let th = [self.ym.e[l * 3] * inv_s, self.ym.e[l * 3 + 1] * inv_s, self.ym.e[l * 3 + 2] * inv_s];
                    let m = &mut self.ym.u[8 * l..8 * l + 8];
                    let un = quat_mul(&quat_load(m), &quat_exp_minus_i(&th));
                    quat_store(&un, m);
                }
            } else {
                let mut th = [0.0f64; 8];
                for l in 0..links {
                    for (c, thc) in th.iter_mut().enumerate().take(ng) {
                        *thc = self.ym.e[l * ng + c] * inv_s;
                    }
                    let ex = self.ym.alg.exp_minus_i(&th[..ng]);
                    let u = self.ym.link(l).mul(&ex);
                    self.ym.set_link(l, &u);
                }
            }
        }
        self.ym.reunitarize_periodic(links);
        self.ym.bump_rev();
    }

    /// Paso del campo tras la materia (modo dinámico): Ẽ −= q²·J y los subpasos.
    pub(crate) fn ym_after_step(&mut self) {
        if self.em.mode != 2 {
            return;
        }
        let q2 = self.em.q * self.em.q;
        for (ev, &jv) in self.ym.e.iter_mut().zip(&self.ym.j) {
            *ev -= q2 * jv;
        }
        self.ym_substeps();
    }

    /// Paso de la caminata de Grover con color (§2.11): moneda por color (o reflexión en muros),
    /// fase con E total, corrientes de color y desplazamiento con los U (o identidad si `em.mode == 0`).
    /// Sin tope.
    pub(crate) fn grover_colour_step<const NC: usize>(&mut self) {
        let nco = self.ncol;
        let namp = NC * nco;
        let stride = 2 * namp;
        let n = self.n;
        // E_eff
        let e_max = self.e_max;
        for (i, dst) in self.e_eff.iter_mut().enumerate().take(n) {
            let b = i * stride;
            let mut e = 0.0f32;
            for &v in &self.buffer_read[b..b + stride] {
                e += v * v;
            }
            *dst = crate::util::e_eff_sat(e, e_max);
        }
        // moneda + fase (o reflexión perfecta en las celdas de muro, idéntica a grover_step)
        let (cm, sm) = (self.cos_m, self.sin_m);
        let f = 2.0 / NC as f32;
        let gamma_phi = self.gravity_phase_active();
        let gam = if gamma_phi { self.grav.gamma_eff() } else { 0.0 };
        let has_walls = self.has_walls;
        let has_pot = self.has_potential;
        for z in 0..self.d {
            for y in 0..self.h {
                for x in 0..self.w {
                    let i = (z * self.h + y) * self.w + x;
                    if has_walls && self.wall[i] != 0 {
                        let p = &mut self.buffer_read[i * stride..(i + 1) * stride];
                        let ch_stride = 2 * nco;
                        for pair in 0..NC / 2 {
                            let o0 = (2 * pair) * ch_stride;
                            let o1 = (2 * pair + 1) * ch_stride;
                            for m in 0..ch_stride {
                                p.swap(o0 + m, o1 + m);
                            }
                        }
                        continue;
                    }
                    let mut wnl = self.omega_nl_at::<NC>(x, y, z);
                    if gamma_phi {
                        wnl += gam * self.phi_total(i);
                    }
                    let theta = if has_pot { self.potential[i] - wnl } else { -wnl };
                    let (ct, st) = crate::util::fast_cos_sin(theta);
                    let p = &mut self.buffer_read[i * stride..(i + 1) * stride];
                    for a in 0..nco {
                        let (mut sr, mut si) = (0.0f32, 0.0f32);
                        for k in 0..NC {
                            sr += p[2 * (k * nco + a)];
                            si += p[2 * (k * nco + a) + 1];
                        }
                        let (fsr, fsi) = (f * sr, f * si);
                        for k in 0..NC {
                            let o = 2 * (k * nco + a);
                            let (re, im) = (p[o], p[o + 1]);
                            let ar = cm * re + sm * (fsi - im);
                            let ai = cm * im - sm * (fsr - re);
                            p[o] = ar * ct + ai * st;
                            p[o + 1] = ai * ct - ar * st;
                        }
                    }
                }
            }
        }
        // corrientes de color (modo dinámico): J^c_a(r) = ψ_{+a}†T^cψ_{+a} − w†T^c w, w = U_a(r)†ψ_{−a}(r+â)
        let plus = [3usize, 1, 5];
        let minus = [2usize, 0, 4];
        let ng = self.ym.ng;
        if self.em.mode == 2 {
            let mut ta = [0.0f64; 8];
            let mut tb = [0.0f64; 8];
            for a in 0..self.dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    let vp = self.colour_vec(i, plus[a]);
                    let u = self.ym.link(a * n + i);
                    let w = u.apply_dag(&self.colour_vec(ip, minus[a]));
                    self.ym.alg.charge(&vp, &mut ta);
                    self.ym.alg.charge(&w, &mut tb);
                    let o = (a * n + i) * ng;
                    for c in 0..ng {
                        self.ym.j[o + c] = ta[c] - tb[c];
                    }
                }
            }
        }
        // desplazamiento con color: con em.mode != 0, ψ'_{+a}(r) = U_a(r−â)·ψ_{+a}(r−â) y
        // ψ'_{−a}(r) = U_a(r)†·ψ_{−a}(r+â); con em.mode == 0, transporte identidad sin leer U.
        let gauge = self.em.mode != 0;
        {
            let src = std::mem::take(&mut self.buffer_read);
            let mut dst = std::mem::take(&mut self.buffer_write);
            let load = |s: &[f32], i: usize, k: usize| -> [C; 3] {
                let b = i * stride + 2 * k * nco;
                let mut v = [cz(); 3];
                for a in 0..nco {
                    v[a] = Complex::new(s[b + 2 * a] as f64, s[b + 2 * a + 1] as f64);
                }
                v
            };
            for i in 0..n {
                for a in 0..self.dim {
                    let im = self.nb(i, a, -1);
                    let ip = self.nb(i, a, 1);
                    let bp = i * stride + 2 * plus[a] * nco;
                    let bm = i * stride + 2 * minus[a] * nco;
                    if gauge {
                        let up = self.ym.link(a * n + im);
                        let vp = up.apply(&load(&src, im, plus[a]));
                        let uc = self.ym.link(a * n + i);
                        let vm = uc.apply_dag(&load(&src, ip, minus[a]));
                        for c in 0..nco {
                            dst[bp + 2 * c] = vp[c].re as f32;
                            dst[bp + 2 * c + 1] = vp[c].im as f32;
                            dst[bm + 2 * c] = vm[c].re as f32;
                            dst[bm + 2 * c + 1] = vm[c].im as f32;
                        }
                    } else {
                        let sp = im * stride + 2 * plus[a] * nco;
                        let sm = ip * stride + 2 * minus[a] * nco;
                        dst[bp..bp + 2 * nco].copy_from_slice(&src[sp..sp + 2 * nco]);
                        dst[bm..bm + 2 * nco].copy_from_slice(&src[sm..sm + 2 * nco]);
                    }
                }
            }
            self.buffer_read = dst;
            self.buffer_write = src;
        }
        self.after_matter_step();
        self.t = self.t.wrapping_add(1);
        self.theta_ref = crate::util::wrap_angle(self.theta_ref + self.mass as f64);
    }

    /// Paso de los quarks de Dirac 2D (§2.14): la caminata de Dirac con enlaces SU(N).
    pub(crate) fn dirac2d_colour_step(&mut self) {
        let (w, h) = (self.w, self.h);
        let n = self.n;
        let nco = self.ncol;
        let stride = 4 * nco;
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let gauge = self.em.mode != 0;
        let dynamic = self.em.mode == 2;
        let ng = self.ym.ng;
        let ld = |b: &[f32], i: usize, comp: usize| -> [C; 3] {
            let o = i * stride + 2 * comp * nco;
            let mut v = [cz(); 3];
            for a in 0..nco {
                v[a] = Complex::new(b[o + 2 * a] as f64, b[o + 2 * a + 1] as f64);
            }
            v
        };
        let st = |b: &mut [f32], i: usize, comp: usize, v: &[C; 3]| {
            let o = i * stride + 2 * comp * nco;
            for a in 0..nco {
                b[o + 2 * a] = v[a].re as f32;
                b[o + 2 * a + 1] = v[a].im as f32;
            }
        };
        let mut ta = [0.0f64; 8];
        let mut tb = [0.0f64; 8];
        // corrientes en x (antes de T_x)
        if dynamic {
            let has_walls = self.has_walls;
            for i in 0..n {
                let ip = self.nb(i, 0, 1);
                if has_walls && (self.wall[i] != 0 || self.wall[ip] != 0) {
                    for c in 0..ng {
                        self.ym.j[i * ng + c] = 0.0;
                    }
                    continue;
                }
                let up = ld(&self.buffer_read, i, 0);
                let w_ = self.ym.link(i).apply_dag(&ld(&self.buffer_read, ip, 1));
                self.ym.alg.charge(&up, &mut ta);
                self.ym.alg.charge(&w_, &mut tb);
                for c in 0..ng {
                    self.ym.j[i * ng + c] = ta[c] - tb[c];
                }
            }
        }
        // T_x y H → buffer_write
        {
            let src = std::mem::take(&mut self.buffer_read);
            let mut dst = std::mem::take(&mut self.buffer_write);
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let im = self.nb(i, 0, -1);
                    let ip = self.nb(i, 0, 1);
                    let mut u = ld(&src, im, 0);
                    let mut d = ld(&src, ip, 1);
                    if gauge {
                        u = self.ym.link(im).apply(&u);
                        d = self.ym.link(i).apply_dag(&d);
                    }
                    let mut a = [cz(); 3];
                    let mut b = [cz(); 3];
                    for c in 0..nco {
                        a[c] = (u[c] + d[c]) * s;
                        b[c] = (u[c] - d[c]) * s;
                    }
                    st(&mut dst, i, 0, &a);
                    st(&mut dst, i, 1, &b);
                }
            }
            if self.has_walls {
                let stride = 2 * self.namp();
                for i in 0..n {
                    if self.wall[i] != 0 {
                        for k in 0..stride {
                            dst[i * stride + k] = 0.0;
                        }
                    }
                }
            }
            self.buffer_read = src;
            self.buffer_write = dst;
        }
        // corrientes en y (antes del salto en y)
        if dynamic {
            let has_walls = self.has_walls;
            for i in 0..n {
                let ip = self.nb(i, 1, 1);
                if has_walls && (self.wall[i] != 0 || self.wall[ip] != 0) {
                    for c in 0..ng {
                        self.ym.j[(n + i) * ng + c] = 0.0;
                    }
                    continue;
                }
                let a = ld(&self.buffer_write, i, 0);
                let w_ = self.ym.link(n + i).apply_dag(&ld(&self.buffer_write, ip, 1));
                self.ym.alg.charge(&a, &mut ta);
                self.ym.alg.charge(&w_, &mut tb);
                for c in 0..ng {
                    self.ym.j[(n + i) * ng + c] = ta[c] - tb[c];
                }
            }
        }
        // salto en y, H, M y e^{−iV} → buffer_read
        let has_v = self.has_potential;
        let mass_field = self.dirac_mass_active();
        {
            let src = std::mem::take(&mut self.buffer_write);
            let mut dst = std::mem::take(&mut self.buffer_read);
            for i in 0..n {
                let im = self.nb(i, 1, -1);
                let ip = self.nb(i, 1, 1);
                let mut a = ld(&src, im, 0);
                let mut b = ld(&src, ip, 1);
                if gauge {
                    a = self.ym.link(n + im).apply(&a);
                    b = self.ym.link(n + i).apply_dag(&b);
                }
                let (cm, sm) = if mass_field { self.dirac_cs(i) } else { (self.cos_m, self.sin_m) };
                let (cm, sm) = (cm as f64, sm as f64);
                let phase = if has_v { C::from_polar(1.0, -(self.potential[i] as f64)) } else { Complex::new(1.0, 0.0) };
                let mut up = [cz(); 3];
                let mut dn = [cz(); 3];
                for c in 0..nco {
                    let u = (a[c] + b[c]) * s;
                    let d = (a[c] - b[c]) * s;
                    up[c] = (u * cm - d * sm) * phase;
                    dn[c] = (u * sm + d * cm) * phase;
                }
                st(&mut dst, i, 0, &up);
                st(&mut dst, i, 1, &dn);
            }
            self.buffer_read = dst;
            self.buffer_write = src;
        }
        if self.has_walls {
            self.absorb_walls();
        }
        self.t = self.t.wrapping_add(1);
    }

    /// En los escenarios de Dirac, los muros absorben: la amplitud que entra se pierde.
    pub(crate) fn absorb_walls(&mut self) {
        let stride = 2 * self.namp();
        for i in 0..self.n {
            if self.wall[i] != 0 {
                for k in 0..stride {
                    self.buffer_read[i * stride + k] = 0.0;
                }
            }
        }
    }

    /// Divergencia covariante Σ_a [Ẽ_a(r) − Ad(U_a(r−â))·Ẽ_a(r−â)] para cualquier campo `YmField`.
    pub(crate) fn ym_field_covdiv_at(&self, ym: &YmField, i: usize, out: &mut [f64]) {
        let n = self.n;
        let ng = ym.ng;
        let mut tmp = [0.0f64; 8];
        out[..ng].fill(0.0);
        for a in 0..self.dim {
            let im = self.nb(i, a, -1);
            let e_here = &ym.e[(a * n + i) * ng..(a * n + i + 1) * ng];
            for (o, &ev) in out[..ng].iter_mut().zip(e_here) {
                *o += ev;
            }
            // Ad(U_a(r−â))·Ẽ_a(r−â)
            let u = ym.link(a * n + im);
            let x = ym.alg.combine(&ym.e[(a * n + im) * ng..(a * n + im + 1) * ng]);
            let ad = u.mul(&x).mul_dag(&u);
            ym.alg.components(&ad, &mut tmp);
            for (o, &tv) in out[..ng].iter_mut().zip(&tmp[..ng]) {
                *o -= tv;
            }
        }
    }

    /// G(r) en `out` (ng componentes).
    pub(crate) fn ym_gauss_at(&self, i: usize, out: &mut [f64]) {
        let ng = self.ym.ng;
        let q2 = self.em.q * self.em.q;
        let mut rho = [0.0f64; 8];
        self.colour_density(i, &mut rho);
        self.ym_field_covdiv_at(&self.ym, i, out);
        for (o, &rv) in out[..ng].iter_mut().zip(&rho[..ng]) {
            *o -= q2 * rv;
        }
    }

    pub(crate) fn ym_store_gauss_ref(&mut self) {
        let ng = self.ym.ng;
        if self.ncol <= 1 || ng == 0 || self.ym.e.len() < self.dim * self.n * ng {
            return;
        }
        let mut g = std::mem::take(&mut self.ym.g_ref);
        if !crate::util::try_resize_vec(&mut g, self.n * ng, 0.0) {
            self.ym.g_ref = g;
            return;
        }
        g.truncate(self.n * ng);
        let mut tmp = [0.0f64; 8];
        for i in 0..self.n {
            self.ym_gauss_at(i, &mut tmp);
            g[i * ng..(i + 1) * ng].copy_from_slice(&tmp[..ng]);
        }
        self.ym.g_ref = g;
    }

    pub(crate) fn ym_gauss_residual(&self) -> f64 {
        let ng = self.ym.ng;
        if self.ym.g_ref.len() < self.n * ng || self.ym.e.len() < self.dim * self.n * ng {
            return 0.0;
        }
        let mut tmp = [0.0f64; 8];
        let mut worst = 0.0f64;
        for i in 0..self.n {
            self.ym_gauss_at(i, &mut tmp);
            for (c, &tc) in tmp.iter().enumerate().take(ng) {
                worst = crate::util::max_propagating_nan(worst, (tc - self.ym.g_ref[i * ng + c]).abs());
            }
        }
        worst
    }

    /// Resuelve −∇²φ^c = src^c (media nula, con U = 1) y suma −∇φ^c a Ẽ.
    pub(crate) fn ym_add_gradient(&mut self, src: &[f64]) {
        let n = self.n;
        let ng = self.ym.ng;
        let Some(mut fft) = self.take_fft() else {
            return;
        };
        if self.em.cbuf.len() != n {
            let Some(v) = crate::util::try_alloc_vec(n, Complex::new(0.0, 0.0)) else {
                self.fft = Some(fft);
                self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
                return;
            };
            self.em.cbuf = v;
        }
        let mut buf = std::mem::take(&mut self.em.cbuf);
        for c in 0..ng {
            for (i, bi) in buf.iter_mut().enumerate().take(n) {
                *bi = Complex::new(src[i * ng + c], 0.0);
            }
            self.poisson_solve_torus_inplace(&mut buf, &mut fft);
            for a in 0..self.dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    self.ym.e[(a * n + i) * ng + c] -= buf[ip].re - buf[i].re;
                }
            }
        }
        self.em.cbuf = buf;
        self.fft = Some(fft);
        self.ym.bump_rev();
    }

    /// U = 1 y Ẽ con la ley de Gauss de la materia y de las cargas externas (§2.11).
    pub(crate) fn ym_init_gauss(&mut self) {
        let n = self.n;
        let ng = self.ym.ng;
        let nn = self.ym.n;
        let m2 = 2 * nn * nn;
        for l in 0..self.dim * n {
            self.ym.u[l * m2..(l + 1) * m2].fill(0.0);
            for i in 0..nn {
                self.ym.u[l * m2 + 2 * (i * nn + i)] = 1.0;
            }
        }
        self.ym.e.fill(0.0);
        let q2 = self.em.q * self.em.q;
        let Some(mut fft) = self.take_fft() else {
            self.ym_store_gauss_ref();
            self.ym.bump_rev();
            return;
        };
        if self.em.cbuf.len() != n {
            let Some(v) = crate::util::try_alloc_vec(n, Complex::new(0.0, 0.0)) else {
                self.fft = Some(fft);
                self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
                return;
            };
            self.em.cbuf = v;
        }
        let mut buf = std::mem::take(&mut self.em.cbuf);
        let mut rho = [0.0f64; 8];
        let has_ext = self.ym.rho_ext.len() >= n * ng;
        // Resolver componente por componente reutilizando `cbuf` reduce 8× el pico de RAM en SU(3).
        for c in 0..ng {
            for (i, bi) in buf.iter_mut().enumerate().take(n) {
                self.colour_density(i, &mut rho);
                let rext = if has_ext { self.ym.rho_ext[i * ng + c] } else { 0.0 };
                *bi = Complex::new(q2 * (rho[c] + rext), 0.0);
            }
            self.poisson_solve_torus_inplace(&mut buf, &mut fft);
            for a in 0..self.dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    self.ym.e[(a * n + i) * ng + c] -= buf[ip].re - buf[i].re;
                }
            }
        }
        self.em.cbuf = buf;
        self.fft = Some(fft);
        self.ym_store_gauss_ref();
        self.ym.bump_rev();
    }

    /// Estima la huella en bytes de activar `ncol` colores (búferes de materia opcionales + YmField + espinores).
    pub(crate) fn estimate_colour_bytes(&self, ncol: usize) -> Option<usize> {
        self.estimate_colour_bytes_inner(ncol, true)
    }

    pub(crate) fn estimate_colour_bytes_gauge_only(&self, ncol: usize) -> Option<usize> {
        self.estimate_colour_bytes_inner(ncol, false)
    }

    fn estimate_colour_bytes_inner(&self, ncol: usize, alloc_matter: bool) -> Option<usize> {
        let ncol = ncol.max(1);
        let mut total = if alloc_matter {
            let n_bufs = if self.sw.active { 1 } else { 2 };
            let buf_elems = self.n.checked_mul(2)?.checked_mul(self.nc.max(1))?.checked_mul(ncol)?;
            buf_elems.checked_mul(n_bufs * std::mem::size_of::<f32>())?
        } else {
            0
        };
        if ncol > 1 {
            let ng = ncol * ncol - 1;
            let links = self.dim.checked_mul(self.n)?;
            let ym_f64 = links
                .checked_mul(2 * ncol * ncol)?
                .checked_add(links.checked_mul(3 * ng)?)?
                .checked_add(self.n.checked_mul(2 * ng)?)?;
            let ym_f32 = self.n.checked_mul(3)?;
            let nb_u32 = links.checked_mul(2)?;
            total = total
                .checked_add(ym_f64.checked_mul(std::mem::size_of::<f64>())?)?
                .checked_add(ym_f32.checked_mul(std::mem::size_of::<f32>())?)?
                .checked_add(nb_u32.checked_mul(std::mem::size_of::<u32>())?)?;
        }
        if alloc_matter && self.sw.active {
            let sw_elems = self.n.checked_mul(2)?.checked_mul(self.sw.ns)?.checked_mul(ncol)?;
            let sw_ph = self.dim.checked_mul(self.n)?.checked_mul(2 * std::mem::size_of::<f64>())?;
            total = total
                .checked_add(sw_elems.checked_mul(2 * std::mem::size_of::<f64>())?)?
                .checked_add(sw_ph)?;
        }
        Some(total)
    }

    /// Reasigna los búferes de la materia para n_c·N amplitudes por celda.
    /// Devuelve `false` sin mutar el estado si excede `MAX_MODE_BYTES`.
    pub(crate) fn resize_colour(&mut self, ncol: usize) -> bool {
        self.resize_colour_inner(ncol, true)
    }

    /// Reasigna solo el campo gauge SU(`ncol`) (sin reservar `buffer_read`/`buffer_write` ociosos,
    /// para modos autónomos como Higgs doblete/adjunto).
    pub(crate) fn resize_colour_gauge_only(&mut self, ncol: usize) -> bool {
        self.resize_colour_inner(ncol, false)
    }

    fn resize_colour_inner(&mut self, ncol: usize, alloc_matter: bool) -> bool {
        if ncol > 1 && !self.check_mode_budget(self.estimate_colour_bytes_inner(ncol, alloc_matter), &format!("SU({ncol})")) {
            return false;
        }
        if alloc_matter {
            let Some(len) = self
                .n
                .checked_mul(2)
                .and_then(|v| v.checked_mul(self.nc.max(1)))
                .and_then(|v| v.checked_mul(ncol.max(1)))
            else {
                self.set_message("Desbordamiento de tamaño de búfer en resize_colour.");
                return false;
            };
            let need_write = !self.sw.active;
            let new_read = if self.buffer_read.len() == len {
                None
            } else {
                let Some(v) = crate::util::try_alloc_vec(len, 0.0f32) else {
                    self.set_message("Memoria insuficiente para los búferes de materia en resize_colour.");
                    return false;
                };
                Some(v)
            };
            let new_write = if !need_write || self.buffer_write.len() == len {
                None
            } else {
                let Some(v) = crate::util::try_alloc_vec(len, 0.0f32) else {
                    self.set_message("Memoria insuficiente para los búferes de materia en resize_colour.");
                    return false;
                };
                Some(v)
            };
            let new_ym = if ncol > 1 {
                let Some(ym) = YmField::try_new(ncol, self.dim, self.n) else {
                    self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                    return false;
                };
                ym
            } else {
                YmField::new_minimal(1, self.dim, 0)
            };
            self.ncol = ncol;
            if let Some(v) = new_read {
                self.buffer_read = v;
            } else {
                self.buffer_read.fill(0.0);
            }
            if !need_write {
                self.buffer_write = Vec::new();
            } else if let Some(v) = new_write {
                self.buffer_write = v;
            } else {
                self.buffer_write.fill(0.0);
            }
            if ncol > 1 {
                self.ensure_nb_tables();
            }
            self.ym = new_ym;
        } else {
            let new_ym = if ncol > 1 {
                let Some(ym) = YmField::try_new(ncol, self.dim, self.n) else {
                    self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                    return false;
                };
                ym
            } else {
                YmField::new_minimal(1, self.dim, 0)
            };
            self.ncol = ncol;
            self.buffer_read = Vec::new();
            self.buffer_write = Vec::new();
            self.e_eff = Vec::new();
            if ncol > 1 {
                self.ensure_nb_tables();
            }
            self.ym = new_ym;
        }
        self.em.mode = 0;
        if alloc_matter && self.sw.active && !self.sw_alloc() {
            return false;
        }
        true
    }

    /// Paquete con vector de color: φ·e_colour en todos los canales (Grover) o el espinor de la
    /// banda ⊗ color (Dirac).
    pub(crate) fn add_colour_packet(&mut self, c0: [f64; 3], sigma: f64, amount: f64, k: [f64; 3], colour: [C; 3]) {
        let [cx, cy, cz_] = c0;
        if !(cx.is_finite()
            && cy.is_finite()
            && cz_.is_finite()
            && sigma.is_finite()
            && amount.is_finite()
            && k.iter().all(|v| v.is_finite())
            && colour.iter().all(|c| c.re.is_finite() && c.im.is_finite()))
            || sigma <= 0.0
            || amount <= 0.0
            || !matches!(self.engine, crate::ActiveEngine::Grover | crate::ActiveEngine::Dirac2d)
            || !self.has_matter_read()
        {
            return;
        }
        let mut sum = 0.0f64;
        self.for_gaussian_cells(cx, cy, cz_, sigma, |_, _, e| sum += e * e);
        if sum <= 0.0 {
            return;
        }
        let amp = (amount / sum).sqrt();
        let nc = self.nc;
        let nco = self.ncol;
        let stride = 2 * nc * nco;
        let inv = 1.0 / (nc as f64).sqrt();
        let cn: f64 = colour.iter().take(nco).map(|v| v.norm_sqr()).sum::<f64>().sqrt().max(1e-300);
        let mut buf = std::mem::take(&mut self.buffer_read);
        self.for_gaussian_cells(cx, cy, cz_, sigma, |cell, r, e| {
            let th = k[0] * r[0] + k[1] * r[1] + k[2] * r[2];
            let ph = C::from_polar(amp * e * inv / cn, th);
            for ch in 0..nc {
                for (a, &col_a) in colour.iter().enumerate().take(nco) {
                    let v = ph * col_a;
                    let o = cell * stride + 2 * (ch * nco + a);
                    buf[o] += v.re as f32;
                    buf[o + 1] += v.im as f32;
                }
            }
        });
        self.buffer_read = buf;
    }

    /// H = ½Σ Ẽ(t−½)·Ẽ(t+½) + W(t): la energía del leapfrog, que se conserva exactamente en la
    /// parte cuadrática. Con ½Σ|Ẽ|² a secas aparece un desfase O((ω·dt)²) de los modos
    /// ultravioleta que parece una deriva. Ẽ(t+½) = Ẽ(t−½) + F(U(t))/s.
    pub(crate) fn ym_energy(&mut self) -> f64 {
        let n = self.n;
        let s = self.em.substeps.max(1) as f64;
        let sync = self.em.mode == 2;
        if sync {
            self.ym_compute_force();
        }
        let e2: f64 = if sync {
            self.ym.e.iter().zip(self.ym.force.iter()).map(|(e, f)| e * (e + f / s)).sum()
        } else {
            self.ym.e.iter().map(|v| v * v).sum()
        };
        let mut w = 0.0;
        if self.ym.n == 2 {
            let u = &self.ym.u;
            for i in 0..n {
                for a in 0..self.dim {
                    let ia = self.nb(i, a, 1);
                    let qa = quat_load(&u[8 * (a * n + i)..8 * (a * n + i) + 8]);
                    for b in (a + 1)..self.dim {
                        let ib = self.nb(i, b, 1);
                        let qb = quat_load(&u[8 * (b * n + i)..8 * (b * n + i) + 8]);
                        let qa_b = quat_load(&u[8 * (a * n + ib)..8 * (a * n + ib) + 8]);
                        let qb_a = quat_load(&u[8 * (b * n + ia)..8 * (b * n + ia) + 8]);
                        // Re Tr((U_a(r+b)·U_b(r))† · (U_b(r+a)·U_a(r))) = 2 · (q1 · q2)
                        let q1 = quat_mul(&qa_b, &qb);
                        let q2 = quat_mul(&qb_a, &qa);
                        let tr_re = 2.0 * (q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]);
                        w += 2.0 - tr_re;
                    }
                }
            }
        } else {
            for i in 0..n {
                for a in 0..self.dim {
                    for b in (a + 1)..self.dim {
                        w += self.ym.n as f64 - self.ym_plaq_p(i, a, b).trace().re;
                    }
                }
            }
        }
        0.5 * e2 + 2.0 * self.em.kappa * w
    }

    /// Carga de color de cada solitón por unidad de norma (la rellena analyze_solitons).
    pub(crate) fn ym_soliton_colours(&mut self) {
        if self.ncol <= 1 {
            return;
        }
        let ng = self.ym.ng;
        let count = self.sol.count;
        if count == 0 || self.sol.labels.len() != self.n {
            return;
        }
        if self.ym.sol_colour.len() < crate::MAX_SOLITONS * 8 {
            self.ym.sol_colour.resize(crate::MAX_SOLITONS * 8, 0.0);
        }
        for v in self.ym.sol_colour.iter_mut().take(count * 8) {
            *v = 0.0;
        }
        let mut rho = [0.0f64; 8];
        let mut acc = vec![0.0f64; count * ng];
        for i in 0..self.n {
            let l = self.sol.labels[i];
            if l < 0 || (l as usize) >= count {
                continue;
            }
            self.colour_density(i, &mut rho);
            for c in 0..ng {
                acc[l as usize * ng + c] += rho[c];
            }
        }
        for s in 0..count {
            let norm = self.sol.stats[s * crate::SOLITON_FIELDS + 1] as f64;
            for c in 0..ng {
                self.ym.sol_colour[s * ng + c] = if norm > 0.0 { (acc[s * ng + c] / norm) as f32 } else { 0.0 };
            }
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.11: 1 = U(1), 2 = SU(2), 3 = SU(3). Solo en el escenario materia; reasigna búferes y
    /// limpia el campo. Con SU(N) el tope se desactiva (§2.5).
    pub fn set_gauge_group(&mut self, n: u32) {
        self.message.clear();
        if self.scenario != 0 {
            self.set_message("El grupo gauge solo se elige en el escenario materia (en Dirac, con set_dirac_colour).");
            return;
        }
        let n = n.clamp(1, 3) as usize;
        if n > 1 && !self.check_mode_budget(self.estimate_colour_bytes(n), &format!("SU({n})")) {
            return;
        }
        self.higgs = crate::higgs::HiggsField::new();
        if !self.resize_colour(n) {
            self.sync_engine();
            return;
        }
        self.em.substeps = if n > 1 { 2 } else { 1 };
        if n > 1 {
            self.em.q = 7e-3;
            self.em.invalidate_phases();
            self.e_cap = 0.0;
        }
        self.sync_engine();
        self.clear();
    }

    pub fn gauge_group(&self) -> u32 {
        self.ncol as u32
    }

    /// §2.14 (2D): 1 = sin color (U(1)), 2 = SU(2), 3 = SU(3) en el escenario Dirac.
    pub fn set_dirac_colour(&mut self, n: u32) {
        self.message.clear();
        if self.scenario != 2 {
            self.set_message("set_dirac_colour solo actúa en el escenario Dirac.");
            return;
        }
        let n = n.clamp(1, 3) as usize;
        if !self.resize_colour(n) {
            return;
        }
        self.fl = crate::flavour::Flavour::new();
        self.em.substeps = 2;
        self.em.q = if n > 1 { 0.5 } else { 1.0 };
        self.em.invalidate_phases();
        self.em.kappa = 1.0;
        self.sync_engine();
        self.clear();
    }

    /// `inject_wavepacket` con el vector de color de la base (SU(2): 0 = ↑, 1 = ↓; SU(3): 0 = rojo,
    /// 1 = verde, 2 = azul). Con U(1) ignora `colour`.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_colour_wavepacket(&mut self, x: i32, y: i32, z: i32, radius: f32, amount: f32, kx: f32, ky: f32, kz: f32, colour: u32) {
        if ![radius, amount, kx, ky, kz].iter().all(|v| v.is_finite()) || radius <= 0.0 || amount <= 0.0 {
            return;
        }
        if self.ncol <= 1 {
            self.inject_wavepacket(x, y, z, radius, amount, kx, ky, kz, 0.0);
            return;
        }
        let c = self.wrap_cell(x, y, z);
        let (cx, cy, czz) = self.coords(c);
        let kz = if self.dim == 3 { kz as f64 } else { 0.0 };
        self.add_colour_packet([cx as f64, cy as f64, czz as f64], radius as f64 / 2.0, amount as f64, [kx as f64, ky as f64, kz], basis_colour(self.ncol, colour as usize));
    }
}

impl QuantumSpacetimeUniverse {
    /// Paquete de color con un vector de color arbitrario (re/im de hasta 3 componentes).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_colour_vector_packet(&mut self, x: f32, y: f32, z: f32, sigma: f32, amount: f32, kx: f32, ky: f32, c0r: f32, c0i: f32, c1r: f32, c1i: f32, c2r: f32, c2i: f32) {
        if ![x, y, z, sigma, amount, kx, ky, c0r, c0i, c1r, c1i, c2r, c2i].iter().all(|v| v.is_finite()) || sigma <= 0.0 || amount <= 0.0 {
            return;
        }
        let col = [Complex::new(c0r as f64, c0i as f64), Complex::new(c1r as f64, c1i as f64), Complex::new(c2r as f64, c2i as f64)];
        self.add_colour_packet([x as f64, y as f64, z as f64], sigma as f64, amount as f64, [kx as f64, ky as f64, 0.0], col);
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Paquete de quark de Dirac 2D (norma 1): espinor de la banda +1 en k ⊗ color de la base.
    pub fn inject_dirac_colour_packet(&mut self, x: f32, y: f32, sigma: f32, kx: f32, ky: f32, colour: u32) {
        if ![x, y, sigma, kx, ky].iter().all(|v| v.is_finite()) || sigma <= 0.0 {
            return;
        }
        let col = basis_colour(self.ncol.max(1), colour as usize);
        self.add_dirac_colour_packet(x as f64, y as f64, sigma as f64, kx as f64, ky as f64, col);
    }

    /// Paquete de quark con un vector de color arbitrario (re/im de hasta 3 componentes).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_dirac_colour_vector_packet(&mut self, x: f32, y: f32, sigma: f32, kx: f32, ky: f32, c0r: f32, c0i: f32, c1r: f32, c1i: f32, c2r: f32, c2i: f32) {
        if ![x, y, sigma, kx, ky, c0r, c0i, c1r, c1i, c2r, c2i].iter().all(|v| v.is_finite()) || sigma <= 0.0 {
            return;
        }
        let col = [Complex::new(c0r as f64, c0i as f64), Complex::new(c1r as f64, c1i as f64), Complex::new(c2r as f64, c2i as f64)];
        self.add_dirac_colour_packet(x as f64, y as f64, sigma as f64, kx as f64, ky as f64, col);
    }

    /// Quark estático (§2.11): ρ_ext = amount·w_colour con perfil gaussiano de σ = 2.
    pub fn add_static_colour_charge(&mut self, x: i32, y: i32, z: i32, amount: f32, colour: u32) {
        self.add_static_colour_charge_sigma(x, y, z, amount, colour, 2.0);
    }

    /// Igual que `add_static_colour_charge`, con la anchura σ elegida.
    #[allow(clippy::too_many_arguments)]
    pub fn add_static_colour_charge_sigma(&mut self, x: i32, y: i32, z: i32, amount: f32, colour: u32, sigma: f32) {
        if !(amount.is_finite() && sigma.is_finite()) {
            return;
        }
        if self.ncol <= 1 {
            self.add_static_charge(x, y, z, amount, sigma);
            return;
        }
        let ng = self.ym.ng;
        let v = basis_colour(self.ncol, colour as usize);
        let mut w = [0.0f64; 8];
        self.ym.alg.charge(&v, &mut w);
        let mut dir = [0.0f64; 8];
        dir[..ng].copy_from_slice(&w[..ng]);
        self.add_static_colour_vector(x, y, z, amount, sigma, &dir[..ng]);
    }
}

impl QuantumSpacetimeUniverse {
    /// Carga de color externa en una dirección arbitraria del álgebra (componentes sobre T^c).
    #[allow(clippy::too_many_arguments)]
    pub fn add_static_colour_vector(&mut self, x: i32, y: i32, z: i32, amount: f32, sigma: f32, dir: &[f64]) {
        if self.ncol <= 1 || !(amount.is_finite() && sigma.is_finite()) || !dir.iter().all(|v| v.is_finite()) {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        if ng == 0 || self.ym.rho_ext.len() < n * ng {
            return;
        }
        let c0 = self.wrap_cell(x, y, z);
        let (cx, cy, cz_) = self.coords(c0);
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let sg = (sigma as f64).max(0.3);
        let Some(mut prof) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
            return;
        };
        let mut tot = 0.0;
        for (i, p) in prof.iter_mut().enumerate() {
            let (px, py, pz) = self.coords(i);
            let dx = crate::util::min_image(px as f64 - cx as f64, dims[0]);
            let dy = crate::util::min_image(py as f64 - cy as f64, dims[1]);
            let dz = if self.dim == 3 { crate::util::min_image(pz as f64 - cz_ as f64, dims[2]) } else { 0.0 };
            *p = (-(dx * dx + dy * dy + dz * dz) / (2.0 * sg * sg)).exp();
            tot += *p;
        }
        if tot <= 0.0 {
            return;
        }
        let q2 = self.em.q * self.em.q;
        let n_dir = ng.min(dir.len());
        let mut coeffs = [0.0f64; 8];
        for (c, &dc) in dir.iter().enumerate().take(n_dir) {
            coeffs[c] = amount as f64 / tot * dc;
        }
        if self.em.mode != 0 {
            // Resolver el Poisson de `prof` una sola vez y escalar el gradiente por `q2 * coeffs[c]`
            // evita reservar `n * ng` y ahorra hasta 8× FFTs en SU(3).
            let Some(mut fft) = self.take_fft() else {
                return;
            };
            if self.em.cbuf.len() != n {
                let Some(v) = crate::util::try_alloc_vec(n, Complex::new(0.0, 0.0)) else {
                    self.fft = Some(fft);
                    self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
                    return;
                };
                self.em.cbuf = v;
            }
            let mut buf = std::mem::take(&mut self.em.cbuf);
            for (i, bi) in buf.iter_mut().enumerate().take(n) {
                *bi = Complex::new(prof[i], 0.0);
            }
            self.poisson_solve_torus_inplace(&mut buf, &mut fft);
            for (i, &p) in prof.iter().enumerate().take(n) {
                for (c, &kc) in coeffs.iter().enumerate().take(n_dir) {
                    self.ym.rho_ext[i * ng + c] += p * kc;
                }
            }
            for a in 0..self.dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    let grad = buf[ip].re - buf[i].re;
                    let base = (a * n + i) * ng;
                    for (c, &kc) in coeffs.iter().enumerate().take(n_dir) {
                        self.ym.e[base + c] -= (q2 * kc) * grad;
                    }
                }
            }
            self.em.cbuf = buf;
            self.fft = Some(fft);
            self.ym.bump_rev();
            self.ym_store_gauss_ref();
        } else {
            for (i, &p) in prof.iter().enumerate().take(n) {
                for (c, &kc) in coeffs.iter().enumerate().take(n_dir) {
                    self.ym.rho_ext[i * ng + c] += p * kc;
                }
            }
        }
        if self.sm.active {
            self.sm_store_gauss_ref();
        } else if self.higgs.mode > 0 {
            self.higgs_store_gauss_ref();
        }
        if self.em.markers.len() + 3 <= 3 * 4096 {
            self.em.markers.push(cx as f32 + 0.5);
            self.em.markers.push(cy as f32 + 0.5);
            self.em.markers.push(3.0);
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Pulso de gluones: U_y(r) ← U_y(r)·exp(i·amplitude·g(x − x₀)·T^component), g gaussiana de
    /// anchura `width`. Polarizado en y, viaja en ±x.
    pub fn inject_gluon_pulse(&mut self, x0: i32, component: u32, amplitude: f32, width: f32) {
        if !(amplitude.is_finite() && width.is_finite()) || width <= 0.0 {
            return;
        }
        if self.ncol <= 1 {
            self.add_photon_pulse(x0 as f32, width, amplitude, 1);
            return;
        }
        if self.dim < 2 {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        let comp = (component as usize).min(ng - 1);
        let w = self.w as f64;
        let mut th = [0.0f64; 8];
        for i in 0..n {
            let x = (i % self.w) as f64;
            let dx = crate::util::min_image(x - x0 as f64, w);
            let g = (-(dx * dx) / (2.0 * (width as f64).powi(2))).exp();
            if g < 1e-14 {
                continue;
            }
            th[comp] = -(amplitude as f64) * g;
            let ex = self.ym.alg.exp_minus_i(&th[..ng]);
            let l = n + i;
            let u = self.ym.link(l).mul(&ex);
            self.ym.set_link(l, &u);
        }
        self.ym_store_gauss_ref();
        if self.higgs.mode >= 2 {
            self.higgs_store_gauss_ref();
        }
    }

    /// Fija enlaces uniformes U_x = exp(−i·ax·T^gx) y U_y = exp(−i·by·T^gy) (precesión de Wong).
    pub fn set_uniform_colour_links(&mut self, ax: f32, gx: u32, by: f32, gy: u32) {
        if self.ncol <= 1 || !(ax.is_finite() && by.is_finite()) {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        let mut t = [0.0f64; 8];
        t[(gx as usize).min(ng - 1)] = ax as f64;
        let ux = self.ym.alg.exp_minus_i(&t[..ng]);
        let mut t = [0.0f64; 8];
        t[(gy as usize).min(ng - 1)] = by as f64;
        let uy = self.ym.alg.exp_minus_i(&t[..ng]);
        for i in 0..n {
            self.ym.set_link(i, &ux);
            if self.dim >= 2 {
                self.ym.set_link(n + i, &uy);
            }
        }
        self.ym_store_gauss_ref();
        if self.higgs.mode >= 2 {
            self.higgs_store_gauss_ref();
        }
    }

    /// Pone un enlace: U_axis(x, y, z) = exp(−iθ·T^generator). Sirve para montar campos de color
    /// a medida en el laboratorio (por ejemplo, un campo T³ abeliano uniforme en el gauge de Landau).
    #[allow(clippy::too_many_arguments)]
    pub fn set_colour_link(&mut self, x: i32, y: i32, z: i32, axis: u32, generator: u32, theta: f32) {
        if self.ncol <= 1 || axis as usize >= self.dim || !theta.is_finite() {
            return;
        }
        let ng = self.ym.ng;
        let mut t = [0.0f64; 8];
        t[(generator as usize).min(ng - 1)] = theta as f64;
        let m = self.ym.alg.exp_minus_i(&t[..ng]);
        let i = self.wrap_cell(x, y, z);
        self.ym.set_link(axis as usize * self.n + i, &m);
        self.ym_store_gauss_ref();
        if self.higgs.mode >= 2 {
            self.higgs_store_gauss_ref();
        }
    }

    /// Tubo de flujo de color en la plaqueta (x, y) con holonomía h = exp(iθ·T^generator), con la
    /// cuerda de Dirac hacia y+ llevando h† en los enlaces U_x que cruza (y su compensador).
    pub fn set_colour_flux_tube(&mut self, x: i32, y: i32, theta: f32, generator: u32) {
        if !theta.is_finite() || self.h < 2 {
            return;
        }
        if self.ncol <= 1 {
            self.add_flux_tube(x, y, theta);
            return;
        }
        let ng = self.ym.ng;
        let mut t = [0.0f64; 8];
        t[(generator as usize).min(ng - 1)] = theta as f64; // exp(−iθT) = h†
        let hd = self.ym.alg.exp_minus_i(&t[..ng]);
        let x0 = crate::util::wrap_i(x, self.w);
        let y0 = crate::util::wrap_i(y, self.h);
        for z in 0..self.d {
            for dy in 1..=self.h / 2 {
                let i = self.idx(x0, (y0 + dy) % self.h, z);
                let u = self.ym.link(i).mul(&hd);
                self.ym.set_link(i, &u);
            }
        }
        if self.em.markers.len() + 3 <= 3 * 4096 {
            self.em.markers.push(x0 as f32 + 0.5);
            self.em.markers.push(y0 as f32 + 0.5);
            self.em.markers.push(1.0);
        }
        self.ym_store_gauss_ref();
        if self.higgs.mode >= 2 {
            self.higgs_store_gauss_ref();
        }
    }

    /// Baño de gluones (§2.11): U = 1, Gauss de la materia y las cargas, y un Ẽ aleatorio
    /// transverso (div Ẽ = 0 con la divergencia hacia atrás) con ⟨Σ_c (Ẽ^c)²⟩ = amplitude² por
    /// enlace. Con U(1), un baño de fotones con A = 0.
    pub fn seed_gluon_bath(&mut self, amplitude: f32, seed: u32) {
        if !amplitude.is_finite() {
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let ng = if self.ncol > 1 { self.ym.ng } else { 1 };
        let Some(links) = dim.checked_mul(n) else {
            return;
        };
        let Some(noise_len) = links.checked_mul(ng) else {
            return;
        };
        let est = links
            .checked_mul(std::mem::size_of::<Complex<f64>>())
            .and_then(|b| b.checked_add(noise_len.checked_mul(std::mem::size_of::<f64>())?));
        if !self.check_mode_budget(est, "el baño de gluones") {
            return;
        }
        let mut comp: Vec<Vec<Complex<f64>>> = Vec::with_capacity(dim);
        for _ in 0..dim {
            let Some(buf) = crate::util::try_alloc_vec(n, Complex::new(0.0, 0.0)) else {
                self.set_message("Memoria insuficiente para asignar el baño de gluones.");
                return;
            };
            comp.push(buf);
        }
        let Some(mut noise) = crate::util::try_alloc_vec(noise_len, 0.0f64) else {
            self.set_message("Memoria insuficiente para asignar el baño de gluones.");
            return;
        };
        if self.ncol > 1 {
            self.ym_init_gauss();
        } else {
            if !self.ensure_em_full_buffers() {
                return;
            }
            self.em_init_gauss();
        }
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x6100_B47A);
        let Some(mut fft) = self.take_fft() else {
            return;
        };
        for c in 0..ng {
            for comp_a in &mut comp {
                for slot in comp_a.iter_mut() {
                    *slot = Complex::new(rng.gauss(), 0.0);
                }
                fft.forward(comp_a);
            }
            for (i, (x, y, z)) in (0..n).map(|i| self.coords(i)).enumerate() {
                let ks = [2.0 * PI * x as f64 / self.w as f64, 2.0 * PI * y as f64 / self.h as f64, 2.0 * PI * z as f64 / self.d as f64];
                // d_a = 1 − e^{−ik_a}; transversal: ê ← ê − d*(d·ê)/|d|²
                let mut d = [Complex::new(0.0, 0.0); 3];
                let mut dn = 0.0;
                for a in 0..dim {
                    d[a] = Complex::new(1.0, 0.0) - Complex::from_polar(1.0, -ks[a]);
                    dn += d[a].norm_sqr();
                }
                if dn < 1e-14 {
                    for comp_a in &mut comp {
                        comp_a[i] = Complex::new(0.0, 0.0);
                    }
                    continue;
                }
                let mut dot = Complex::new(0.0, 0.0);
                for a in 0..dim {
                    dot += d[a] * comp[a][i];
                }
                for a in 0..dim {
                    comp[a][i] -= d[a].conj() * dot / dn;
                }
            }
            for a in 0..dim {
                fft.inverse(&mut comp[a]);
                for i in 0..n {
                    noise[(a * n + i) * ng + c] = comp[a][i].re;
                }
            }
        }
        self.fft = Some(fft);
        let ms: f64 = noise.iter().map(|v| v * v).sum::<f64>() / (dim * n) as f64;
        let s = if ms > 0.0 { amplitude as f64 / ms.sqrt() } else { 0.0 };
        if self.ncol > 1 {
            for (ev, &nv) in self.ym.e.iter_mut().zip(&noise).take(dim * n * ng) {
                *ev += s * nv;
            }
            self.ym_store_gauss_ref();
            self.ym.bump_rev();
        } else {
            if !self.ensure_em_full_buffers() {
                return;
            }
            for (ev, &nv) in self.em.e.iter_mut().zip(&noise).take(dim * n) {
                *ev += s * nv;
            }
            self.em.invalidate_phases();
        }
    }

    /// Ẽ += ε·F(U)/max|F|: una perturbación que respeta la ley de Gauss exactamente (caos).
    pub fn perturb_gauge_field(&mut self, epsilon: f32) {
        if !epsilon.is_finite() {
            return;
        }
        if self.ncol > 1 {
            self.ym_compute_force();
            let fmax = self.ym.force.iter().fold(0.0f64, |m, v| crate::util::max_propagating_nan(m, v.abs()));
            if fmax > 0.0 && fmax.is_finite() {
                let s = epsilon as f64 / fmax;
                for (ev, &fv) in self.ym.e.iter_mut().zip(&self.ym.force) {
                    *ev += s * fv;
                }
                self.ym.bump_rev();
            }
        } else {
            if !self.ensure_em_full_buffers() {
                return;
            }
            let Some(mut f) = crate::util::try_alloc_vec(self.dim * self.n, 0.0f64) else {
                self.set_message("Memoria insuficiente para perturbar el campo gauge.");
                return;
            };
            self.accumulate_curl_b(&self.em.a, &mut f, false, 0.0);
            let fmax = f.iter().fold(0.0f64, |m, v| crate::util::max_propagating_nan(m, v.abs()));
            if fmax > 0.0 && fmax.is_finite() {
                let s = epsilon as f64 / fmax;
                for (ev, &fv) in self.em.e.iter_mut().zip(&f) {
                    *ev += s * fv;
                }
            }
        }
    }

    /// ⟨|Tr P − Tr P′|⟩/N sobre todas las plaquetas: distancia invariante gauge entre dos campos
    /// (Müller y Trayanov). Exige la misma malla y el mismo grupo. Con U(1), con e^{iB}.
    pub fn plaquette_distance(&self, other: &QuantumSpacetimeUniverse) -> f64 {
        if (other.w, other.h, other.d, other.ncol) != (self.w, self.h, self.d, self.ncol) {
            return f64::NAN;
        }
        let mut s = 0.0;
        let mut cnt = 0usize;
        for i in 0..self.n {
            for a in 0..self.dim {
                for b in (a + 1)..self.dim {
                    let d = if self.ncol > 1 {
                        (self.ym_plaq_p(i, a, b).trace() - other.ym_plaq_p(i, a, b).trace()).norm() / self.ym.n as f64
                    } else {
                        (C::from_polar(1.0, self.plaquette_b(i, a, b)) - C::from_polar(1.0, other.plaquette_b(i, a, b))).norm()
                    };
                    s += d;
                    cnt += 1;
                }
            }
        }
        s / cnt.max(1) as f64
    }

    /// Copia el campo gauge (U(1) o SU(N)) y la materia de otro universo con la misma malla.
    pub fn copy_gauge_from(&mut self, other: &QuantumSpacetimeUniverse) {
        if (other.w, other.h, other.d, other.ncol) != (self.w, self.h, self.d, self.ncol)
            || other.engine != self.engine
            || other.higgs.mode != self.higgs.mode
            || (self.higgs.mode >= 1
                && (other.higgs.nf != self.higgs.nf
                    || other.higgs.phi.len() != self.higgs.phi.len()
                    || other.higgs.pi.len() != self.higgs.pi.len()))
            || self.sm.active
            || other.sm.active
            || (other.sw.active, other.sw.ns, other.sw.weyl, other.sw.slice)
                != (self.sw.active, self.sw.ns, self.sw.weyl, self.sw.slice)
            || other.buffer_read.len() != self.buffer_read.len()
        {
            return;
        }
        let higgs_cloned = if self.higgs.mode >= 1 {
            let clone_if_diff_f64 = |dst: &[f64], src: &[f64]| -> Option<Option<Vec<f64>>> {
                if dst.len() == src.len() {
                    Some(None)
                } else {
                    crate::util::try_clone_slice(src).map(Some)
                }
            };
            let clone_if_diff_u8 = |dst: &[u8], src: &[u8]| -> Option<Option<Vec<u8>>> {
                if dst.len() == src.len() {
                    Some(None)
                } else {
                    crate::util::try_clone_slice(src).map(Some)
                }
            };
            match (
                clone_if_diff_f64(&self.higgs.g_ref, &other.higgs.g_ref),
                clone_if_diff_u8(&self.higgs.pinned, &other.higgs.pinned),
                clone_if_diff_f64(&self.higgs.pin_val, &other.higgs.pin_val),
                clone_if_diff_u8(&self.higgs.frozen_link, &other.higgs.frozen_link),
                clone_if_diff_f64(&self.higgs.string_b, &other.higgs.string_b),
            ) {
                (Some(g_ref), Some(pinned), Some(pin_val), Some(frozen_link), Some(string_b)) => {
                    Some((g_ref, pinned, pin_val, frozen_link, string_b))
                }
                _ => {
                    self.set_message("Memoria insuficiente al asignar los búferes del campo de Higgs.");
                    return;
                }
            }
        } else {
            None
        };
        let copy_ym = self.ncol > 1 && other.ym.u.len() == self.ym.u.len();
        let ym_rho_ext_cloned = if copy_ym
            && other.ym.rho_ext.len() != self.ym.rho_ext.len()
            && !other.ym.rho_ext.is_empty()
        {
            let Some(v) = crate::util::try_clone_slice(&other.ym.rho_ext) else {
                self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                return;
            };
            Some(v)
        } else {
            None
        };
        let ym_g_ref_cloned = if copy_ym
            && other.ym.g_ref.len() != self.ym.g_ref.len()
            && !other.ym.g_ref.is_empty()
        {
            let Some(v) = crate::util::try_clone_slice(&other.ym.g_ref) else {
                self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                return;
            };
            Some(v)
        } else {
            None
        };
        let copy_sw = self.sw.active && other.sw.active && self.sw.psi.len() == other.sw.psi.len();
        let sw_cloned = if copy_sw {
            let mut parts: Vec<Vec<f64>> = Vec::new();
            if parts.try_reserve_exact(other.sw.parts.len()).is_err() {
                self.set_message("Memoria insuficiente para asignar los búferes de espinores 3D/Weyl.");
                return;
            }
            for p in &other.sw.parts {
                let Some(pc) = crate::util::try_clone_slice(p) else {
                    self.set_message("Memoria insuficiente para asignar los búferes de espinores 3D/Weyl.");
                    return;
                };
                parts.push(pc);
            }
            let (Some(part_centers), Some(mass_cell)) = (
                crate::util::try_clone_slice(&other.sw.part_centers),
                crate::util::try_clone_slice(&other.sw.mass_cell),
            ) else {
                self.set_message("Memoria insuficiente para asignar los búferes de espinores 3D/Weyl.");
                return;
            };
            Some((parts, part_centers, mass_cell))
        } else {
            None
        };

        self.copy_em_from(other);
        if copy_ym {
            self.ym.u.copy_from_slice(&other.ym.u);
            if other.ym.e.len() == self.ym.e.len() {
                self.ym.e.copy_from_slice(&other.ym.e);
            } else {
                self.ym.e.fill(0.0);
            }
            if other.ym.rho_ext.len() == self.ym.rho_ext.len() {
                self.ym.rho_ext.copy_from_slice(&other.ym.rho_ext);
            } else if let Some(v) = ym_rho_ext_cloned {
                self.ym.rho_ext = v;
            } else {
                self.ym.rho_ext.fill(0.0);
            }
            if other.ym.g_ref.len() == self.ym.g_ref.len() {
                self.ym.g_ref.copy_from_slice(&other.ym.g_ref);
            } else if let Some(v) = ym_g_ref_cloned {
                self.ym.g_ref = v;
            } else {
                self.ym.g_ref.fill(0.0);
            }
            self.ym.bump_rev();
        }
        self.buffer_read.copy_from_slice(&other.buffer_read);
        if let Some((parts, part_centers, mass_cell)) = sw_cloned {
            let need_rebuild =
                self.sw.fixed_order != other.sw.fixed_order || self.sw.variant != other.sw.variant;
            self.sw.psi.copy_from_slice(&other.sw.psi);
            self.sw.parts = parts;
            self.sw.part_centers = part_centers;
            self.sw.mass_kind = other.sw.mass_kind;
            self.sw.mass_cell = mass_cell;
            self.sw.fixed_order = other.sw.fixed_order;
            self.sw.variant = other.sw.variant;
            self.sw.kz = other.sw.kz;
            self.sw.distinct = other.sw.distinct;
            self.sw.parts_mode = other.sw.parts_mode;
            self.sw.spin_dir = other.sw.spin_dir;
            if need_rebuild {
                self.sw.rebuild();
            }
        }
        if let Some((g_ref_c, pinned_c, pin_val_c, frozen_c, string_b_c)) = higgs_cloned {
            self.higgs.v = other.higgs.v;
            self.higgs.lambda = other.higgs.lambda;
            self.higgs.bias = other.higgs.bias;
            self.higgs.g = other.higgs.g;
            self.higgs.gp = other.higgs.gp;
            self.higgs.has_pins = other.higgs.has_pins;
            self.higgs.has_frozen = other.higgs.has_frozen;
            self.higgs.has_string = other.higgs.has_string;
            self.higgs.phi.copy_from_slice(&other.higgs.phi);
            self.higgs.pi.copy_from_slice(&other.higgs.pi);
            if let Some(v) = g_ref_c {
                self.higgs.g_ref = v;
            } else {
                self.higgs.g_ref.copy_from_slice(&other.higgs.g_ref);
            }
            if let Some(v) = pinned_c {
                self.higgs.pinned = v;
            } else {
                self.higgs.pinned.copy_from_slice(&other.higgs.pinned);
            }
            if let Some(v) = pin_val_c {
                self.higgs.pin_val = v;
            } else {
                self.higgs.pin_val.copy_from_slice(&other.higgs.pin_val);
            }
            if let Some(v) = frozen_c {
                self.higgs.frozen_link = v;
            } else {
                self.higgs.frozen_link.copy_from_slice(&other.higgs.frozen_link);
            }
            if let Some(v) = string_b_c {
                self.higgs.string_b = v;
            } else {
                self.higgs.string_b.copy_from_slice(&other.higgs.string_b);
            }
            self.higgs.vortices.clear();
            self.higgs.energy_density.clear();
            if self.higgs.mode == 2 {
                self.em.q = 0.5 * self.higgs.gp;
            }
            self.higgs_enforce_cfl();
            if self.higgs.g_ref.is_empty() {
                self.higgs_store_gauss_ref();
            }
        }
    }

    /// Ẽ^c_a en un enlace.
    pub fn colour_link_e(&self, x: i32, y: i32, z: i32, axis: u32, component: u32) -> f64 {
        if self.ncol <= 1 {
            return self.link_e(x, y, z, axis);
        }
        let a = (axis as usize).min(self.dim - 1);
        let c = (component as usize).min(self.ym.ng - 1);
        self.ym.e[(a * self.n + self.wrap_cell(x, y, z)) * self.ym.ng + c]
    }
}

impl QuantumSpacetimeUniverse {
    /// n × (N² − 1) floats: carga de color de cada solitón por unidad de norma (depende del gauge).
    pub fn soliton_colour_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.ym.sol_colour)
    }

    /// Número de f32 en `soliton_colour_ptr`.
    pub fn soliton_colour_len(&self) -> u32 {
        self.ym.sol_colour.len() as u32
    }

    /// Energía eléctrica ½|Ẽ|² y magnética 2κ(N − Re Tr P) por celda (modo 4 y laboratorio).
    pub fn compute_colour_field_densities(&mut self) {
        if self.ncol <= 1 {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        if !crate::util::try_resize_vec(&mut self.ym.elec_density, n, 0.0)
            || !crate::util::try_resize_vec(&mut self.ym.mag_density, n, 0.0)
            || !crate::util::try_resize_vec(&mut self.ym.energy_density, n, 0.0)
        {
            self.ym.elec_density.clear();
            self.ym.mag_density.clear();
            self.ym.energy_density.clear();
            return;
        }
        for i in 0..n {
            let mut el = 0.0;
            let mut mg = 0.0;
            for a in 0..self.dim {
                for c in 0..ng {
                    el += 0.5 * self.ym.e[(a * n + i) * ng + c].powi(2);
                }
                for b in (a + 1)..self.dim {
                    mg += 2.0 * self.em.kappa * (self.ym.n as f64 - self.ym_plaq_p(i, a, b).trace().re);
                }
            }
            self.ym.elec_density[i] = el as f32;
            self.ym.mag_density[i] = mg as f32;
            self.ym.energy_density[i] = (el + mg) as f32;
        }
    }

    pub fn colour_electric_density_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.ym.elec_density)
    }

    /// Número de f32 en `colour_electric_density_ptr`.
    pub fn colour_electric_density_len(&self) -> u32 {
        self.ym.elec_density.len() as u32
    }

    /// Norma del vector de color proyectada sobre un color de la base (fracción de la norma).
    pub fn colour_fraction(&self, colour: u32) -> f64 {
        if self.ncol <= 1 {
            return 1.0;
        }
        if !self.has_matter_read() {
            return 0.0;
        }
        let nco = self.ncol;
        let c = (colour as usize).min(nco - 1);
        let stride = 2 * self.nc * nco;
        let (mut s, mut tot) = (0.0f64, 0.0f64);
        for i in 0..self.n {
            for k in 0..self.nc {
                for a in 0..nco {
                    let o = i * stride + 2 * (k * nco + a);
                    let e = (self.buffer_read[o] as f64).powi(2) + (self.buffer_read[o + 1] as f64).powi(2);
                    tot += e;
                    if a == c {
                        s += e;
                    }
                }
            }
        }
        if tot > 0.0 {
            s / tot
        } else {
            0.0
        }
    }

    /// Centroide (eje 0 o 1) de la densidad del color `colour` con media circular (Wong).
    pub fn colour_centroid(&self, axis: u32, colour: u32) -> f64 {
        if !self.has_matter_read() {
            return f64::NAN;
        }
        let nco = self.ncol.max(1);
        let c = (colour as usize).min(nco - 1);
        let stride = 2 * self.nc * nco;
        let a = (axis as usize).min(self.dim - 1);
        let l_len = [self.w, self.h, self.d][a];
        if l_len == 0 {
            return f64::NAN;
        }
        let mut marg = vec![0.0f64; l_len];
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let mut e = 0.0;
            for k in 0..self.nc {
                let o = i * stride + 2 * (k * nco + c);
                e += (self.buffer_read[o] as f64).powi(2) + (self.buffer_read[o + 1] as f64).powi(2);
            }
            marg[[x, y, z][a]] += e;
        }
        crate::util::circular_mean_marginal(&marg)
    }

    /// Ω(r) = exp(i·amplitude·ξ^c·T^c): ψ → Ω·ψ, U_a → Ω(r+â)·U_a·Ω(r)†, Ẽ_a → Ad(Ω(r))·Ẽ_a y
    /// G_ref → Ad(Ω)·G_ref. Las densidades, |Ẽ|², Re Tr P y el residuo de Gauss no cambian.
    pub(crate) fn ym_random_gauge(&mut self, amplitude: f32, seed: u32) {
        if !amplitude.is_finite() || self.ncol <= 1 {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        let nco = self.ncol;
        let est_bytes = n.checked_mul(std::mem::size_of::<Mat>());
        if !self.check_mode_budget(est_bytes, "la transformación gauge SU(N)") {
            return;
        }
        let Some(mut omegas) = crate::util::try_alloc_vec(n, Mat::identity(nco)) else {
            self.set_message("Memoria insuficiente para la transformación gauge SU(N).");
            return;
        };
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x5u64 << 40);
        for slot in &mut omegas {
            let mut th = [0.0f64; 8];
            for v in th.iter_mut().take(ng) {
                *v = -(amplitude as f64) * rng.gauss();
            }
            *slot = self.ym.alg.exp_minus_i(&th[..ng]);
        }
        // materia (con el motor de espinores, su estado en f64 y sus partes)
        if self.sw.active {
            let ns = self.sw.ns;
            let st = 2 * ns * nco;
            let mut bufs = vec![std::mem::take(&mut self.sw.psi)];
            bufs.extend(std::mem::take(&mut self.sw.parts));
            for b in bufs.iter_mut() {
                for (i, omega) in omegas.iter().enumerate() {
                    for k in 0..ns {
                        let o = i * st + 2 * k * nco;
                        let mut v = [cz(); 3];
                        for (a, slot) in v.iter_mut().enumerate().take(nco) {
                            *slot = Complex::new(b[o + 2 * a], b[o + 2 * a + 1]);
                        }
                        let r = omega.apply(&v);
                        for (a, &ra) in r.iter().enumerate().take(nco) {
                            b[o + 2 * a] = ra.re;
                            b[o + 2 * a + 1] = ra.im;
                        }
                    }
                }
            }
            self.sw.psi = bufs.remove(0);
            self.sw.parts = bufs;
            self.sw_mirror();
        } else if self.has_matter_read() {
            let stride = self.stride();
            for (i, omega) in omegas.iter().enumerate() {
                for k in 0..self.nc {
                    let v = self.colour_vec(i, k);
                    let r = omega.apply(&v);
                    let b = i * stride + 2 * k * nco;
                    for (a, &ra) in r.iter().enumerate().take(nco) {
                        self.buffer_read[b + 2 * a] = ra.re as f32;
                        self.buffer_read[b + 2 * a + 1] = ra.im as f32;
                    }
                }
            }
        }
        let mut tmp = [0.0f64; 8];
        for a in 0..self.dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                let l = a * n + i;
                let u = omegas[ip].mul(&self.ym.link(l)).mul_dag(&omegas[i]);
                self.ym.set_link(l, &u);
                let x = self.ym.alg.combine(&self.ym.e[l * ng..(l + 1) * ng]);
                let ad = omegas[i].mul(&x).mul_dag(&omegas[i]);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.e[l * ng..(l + 1) * ng].copy_from_slice(&tmp[..ng]);
            }
        }
        let has_gref = self.ym.g_ref.len() >= n * ng;
        let has_rext = self.ym.rho_ext.len() >= n * ng;
        let rot_mass = self.sw.active
            && self.sw.mass_kind == 2
            && nco == 2
            && ng == 3
            && self.sw.mass_cell.len() >= 4 * n;
        for (i, om) in omegas.iter().enumerate() {
            if has_gref {
                let x = self.ym.alg.combine(&self.ym.g_ref[i * ng..(i + 1) * ng]);
                let ad = om.mul(&x).mul_dag(om);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.g_ref[i * ng..(i + 1) * ng].copy_from_slice(&tmp[..ng]);
            }
            if has_rext {
                let x = self.ym.alg.combine(&self.ym.rho_ext[i * ng..(i + 1) * ng]);
                let ad = om.mul(&x).mul_dag(om);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.rho_ext[i * ng..(i + 1) * ng].copy_from_slice(&tmp[..ng]);
            }
            if rot_mass {
                // Covarianza de M = cos μ − i·sin μ·β⊗(n·τ): n(r) → Ad(Ω(r))·n(r)
                let x = self.ym.alg.combine(&self.sw.mass_cell[4 * i + 1..4 * i + 4]);
                let ad = om.mul(&x).mul_dag(om);
                self.ym.alg.components(&ad, &mut tmp);
                self.sw.mass_cell[4 * i + 1..4 * i + 4].copy_from_slice(&tmp[..3]);
            }
        }
    }

    pub(crate) fn add_dirac_colour_packet(&mut self, x0: f64, y0: f64, sigma: f64, kx: f64, ky: f64, col: [C; 3]) {
        if !matches!(self.engine, crate::ActiveEngine::Dirac2d)
            || !(x0.is_finite()
                && y0.is_finite()
                && sigma.is_finite()
                && kx.is_finite()
                && ky.is_finite()
                && col.iter().all(|c| c.re.is_finite() && c.im.is_finite()))
            || sigma <= 0.0
        {
            return;
        }
        let nco = self.ncol.max(1);
        let stride = 4 * nco;
        if self.buffer_read.len() < self.n * stride {
            return;
        }
        let spinor = crate::dirac2d::su2_band(&crate::dirac2d::dirac2d_matrix(self.mass as f64, kx, ky), 1).1;
        let cn: f64 = col.iter().take(nco).map(|v| v.norm_sqr()).sum::<f64>().sqrt().max(1e-300);
        let (w, h) = (self.w as f64, self.h as f64);
        let rc = 4.0 * sigma;
        let mut norm = 0.0;
        for i in 0..self.n {
            if self.has_walls && self.wall[i] != 0 {
                continue;
            }
            let (x, y, _) = self.coords(i);
            let dx = crate::util::min_image(x as f64 - x0, w);
            let dy = crate::util::min_image(y as f64 - y0, h);
            if dx.abs() > rc || dy.abs() > rc {
                continue;
            }
            norm += (-(dx * dx + dy * dy) / (sigma * sigma)).exp();
        }
        if norm <= 0.0 {
            return;
        }
        let amp = 1.0 / norm.sqrt();
        for i in 0..self.n {
            if self.has_walls && self.wall[i] != 0 {
                continue;
            }
            let (x, y, _) = self.coords(i);
            let dx = crate::util::min_image(x as f64 - x0, w);
            let dy = crate::util::min_image(y as f64 - y0, h);
            if dx.abs() > rc || dy.abs() > rc {
                continue;
            }
            let e = amp * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
            let ph = C::from_polar(e, kx * dx + ky * dy);
            for (comp, &sp) in spinor.iter().enumerate() {
                for (a, &ca) in col.iter().enumerate().take(nco) {
                    let v = ph * sp * ca / cn;
                    let o = i * stride + 2 * (comp * nco + a);
                    self.buffer_read[o] += v.re as f32;
                    self.buffer_read[o + 1] += v.im as f32;
                }
            }
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Puntero al campo eléctrico de los enlaces (f64): Ẽ de SU(N) (dim·N_celdas·(N² − 1)) o E de U(1).
    pub fn gauge_e_ptr(&self) -> *const f64 {
        if self.ncol > 1 {
            crate::util::slice_ptr_or_null(&self.ym.e)
        } else {
            crate::util::slice_ptr_or_null(&self.em.e)
        }
    }

    /// Número de f64 en `gauge_e_ptr`.
    pub fn gauge_e_len(&self) -> u32 {
        if self.ncol > 1 {
            self.ym.e.len() as u32
        } else {
            self.em.e.len() as u32
        }
    }

    /// Flujo de T^c por plaqueta (a, b) en una celda: 2·Im Tr(T^c·P_ab) (SU(N)).
    pub fn colour_plaquette_flux(&self, x: i32, y: i32, z: i32, component: u32) -> f64 {
        if self.ncol <= 1 {
            return self.plaquette_field(x, y, z, 0, 1);
        }
        let i = self.wrap_cell(x, y, z);
        let p = self.ym_plaq_p(i, 0, 1);
        let c = (component as usize).min(self.ym.ng - 1);
        2.0 * self.ym.alg.t[c].mul(&p).trace().im
    }
}
