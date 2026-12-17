//! Modo electromagnetismo (§2.9 y §2.10): un campo gauge U(1) clásico en los enlaces, en la
//! formulación hamiltoniana de Wilson (Kogut–Susskind), acoplado a la caminata con fases de
//! Peierls. A_a(r) vive en el enlace r → r + â; B_ab(r) = A_a(r) + A_b(r+â) − A_a(r+b̂) − A_b(r).
//! Dinámica de Maxwell en gauge temporal con leapfrog y subpasos:
//!   E_a ← E_a − q·J_a (una vez); s veces: E_a ← E_a + (κ/s)·Σ_b [B_ab(r) − B_ab(r − b̂)], A ← A − E/s.
//! La ley de Gauss div E = q(ρ − ⟨ρ⟩) + (ρ_ext − ⟨ρ_ext⟩) se conserva exactamente (salvo el
//! redondeo de la materia en f32). Es electromagnetismo clásico real, no QED.

use crate::fftn::FftN;
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

pub struct EmField {
    pub mode: u32,
    pub q: f64,
    pub kappa: f64,
    pub substeps: u32,
    pub eta: f64,
    /// Amortiguamiento fuera de los subpasos (solo para el test 107, que comprueba que diverge).
    pub damp_outside: bool,
    pub a: Vec<f64>,
    pub e: Vec<f64>,
    pub j: Vec<f64>,
    pub j_ext: Vec<f64>,
    pub has_j_ext: bool,
    pub j_ext_omega: f64,
    /// Las corrientes externas se encienden linealmente durante estos pasos (0 = de golpe).
    pub j_ext_ramp: u32,
    pub rho_ext: Vec<f64>,
    pub has_ext: bool,
    pub uniform_e: [f64; 3],
    /// (cos qA, sin qA) por enlace, recalculados cuando A cambia.
    pub ph: Vec<f32>,
    pub ph_valid: bool,
    pub phase_gen: u64,
    pub book_capacity: bool,
    pub absorb: Vec<f32>,
    pub has_absorb: bool,
    pub energy_density: Vec<f32>,
    pub markers: Vec<f32>,
    pub cbuf: Vec<Complex<f64>>,
    pub compact: bool,
    /// Fotón oscuro U(1)_D con mezcla cinética ε y masa m_A' (Fase 14; vacío mientras dp_active = false).
    pub dp_active: bool,
    pub dp_eps: f64,
    pub dp_mass: f64,
    pub dp_a: Vec<f64>,
    pub dp_e: Vec<f64>,
    pub dp_force: Vec<f64>,
    /// Vecinos r + â y r − â de cada celda (tablas, para no dividir en los bucles internos).
    pub nbp: Vec<u32>,
    pub nbm: Vec<u32>,
}

impl EmField {
    pub fn new(_w: usize, _h: usize, _d: usize) -> Self {
        EmField {
            mode: 0,
            q: 4e-3,
            kappa: 0.25,
            substeps: 1,
            eta: 0.0,
            damp_outside: false,
            a: Vec::new(),
            e: Vec::new(),
            j: Vec::new(),
            j_ext: Vec::new(),
            has_j_ext: false,
            j_ext_omega: 0.0,
            j_ext_ramp: 0,
            rho_ext: Vec::new(),
            has_ext: false,
            uniform_e: [0.0; 3],
            ph: Vec::new(),
            ph_valid: false,
            phase_gen: 1,
            book_capacity: true,
            absorb: Vec::new(),
            has_absorb: false,
            energy_density: Vec::new(),
            markers: Vec::new(),
            cbuf: Vec::new(),
            compact: false,
            dp_active: false,
            dp_eps: 0.0,
            dp_mass: 0.0,
            dp_a: Vec::new(),
            dp_e: Vec::new(),
            dp_force: Vec::new(),
            nbp: Vec::new(),
            nbm: Vec::new(),
        }
    }

    /// Marca como obsoletas las cachés de fases de enlace (`em.ph` y `sw.ph`).
    #[inline]
    pub fn invalidate_phases(&mut self) {
        self.ph_valid = false;
        self.phase_gen = self.phase_gen.wrapping_add(1);
    }
}

impl QuantumSpacetimeUniverse {
    /// Construye de forma diferida y falible las tablas de vecinos `nbp`/`nbm` (r ± â).
    pub(crate) fn ensure_nb_tables(&mut self) -> bool {
        let Some(links) = self.dim.checked_mul(self.n) else {
            return false;
        };
        if self.em.nbp.len() == links && self.em.nbm.len() == links {
            return true;
        }
        let (w, h, d, dim, n) = (self.w, self.h, self.d, self.dim, self.n);
        let (Some(mut nbp), Some(mut nbm)) =
            (crate::util::try_alloc_vec(links, 0u32), crate::util::try_alloc_vec(links, 0u32))
        else {
            self.em.nbp = Vec::new();
            self.em.nbm = Vec::new();
            self.set_message("Memoria insuficiente para asignar las tablas de vecinos del campo EM.");
            return false;
        };
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let i = (z * h + y) * w + x;
                    let id = |xx: usize, yy: usize, zz: usize| ((zz * h + yy) * w + xx) as u32;
                    nbp[i] = id((x + 1) % w, y, z);
                    nbm[i] = id((x + w - 1) % w, y, z);
                    nbp[n + i] = id(x, (y + 1) % h, z);
                    nbm[n + i] = id(x, (y + h - 1) % h, z);
                    if dim == 3 {
                        nbp[2 * n + i] = id(x, y, (z + 1) % d);
                        nbm[2 * n + i] = id(x, y, (z + d - 1) % d);
                    }
                }
            }
        }
        self.em.nbp = nbp;
        self.em.nbm = nbm;
        true
    }

    /// Reserva de forma diferida y falible los búferes mínimos del campo U(1) estático (`a`, `ph`, `nbp`/`nbm`, `energy_density`).
    pub(crate) fn ensure_em_static_buffers(&mut self) -> bool {
        let Some(links) = self.dim.checked_mul(self.n) else {
            return false;
        };
        let n = self.n;
        let already = self.em.nbp.len() == links
            && self.em.nbm.len() == links
            && self.em.a.len() == links
            && self.em.ph.len() == 2 * links
            && self.em.energy_density.len() == n;
        if already {
            return true;
        }
        let est = links
            .checked_mul(
                2 * std::mem::size_of::<u32>()
                    + std::mem::size_of::<f64>()
                    + 2 * std::mem::size_of::<f32>(),
            )
            .and_then(|b| b.checked_add(n.checked_mul(std::mem::size_of::<f32>())?));
        if !self.check_mode_budget(est, "el campo electromagnético U(1)") {
            return false;
        }
        if !self.ensure_nb_tables() {
            return false;
        }
        if self.em.a.len() != links {
            let Some(v) = crate::util::try_alloc_vec(links, 0.0f64) else {
                self.release_em_buffers();
                self.set_message("Memoria insuficiente para asignar el campo electromagnético U(1).");
                return false;
            };
            self.em.a = v;
        }
        if self.em.ph.len() != 2 * links {
            let Some(v) = crate::util::try_alloc_vec(2 * links, 0.0f32) else {
                self.release_em_buffers();
                self.set_message("Memoria insuficiente para asignar las fases del campo U(1).");
                return false;
            };
            self.em.ph = v;
            self.em.invalidate_phases();
        }
        if self.em.energy_density.len() != n {
            let Some(v) = crate::util::try_alloc_vec(n, 0.0f32) else {
                self.release_em_buffers();
                self.set_message("Memoria insuficiente para asignar la densidad de energía U(1).");
                return false;
            };
            self.em.energy_density = v;
        }
        true
    }

    /// Reserva los búferes completos (incluyendo `e`, `j`, `j_ext`, `rho_ext`, `absorb`) de U(1) dinámico.
    pub(crate) fn ensure_em_full_buffers(&mut self) -> bool {
        let Some(links) = self.dim.checked_mul(self.n) else {
            return false;
        };
        let n = self.n;
        let already = self.em.nbp.len() == links
            && self.em.nbm.len() == links
            && self.em.a.len() == links
            && self.em.e.len() == links
            && self.em.j.len() == links
            && self.em.j_ext.len() == links
            && self.em.rho_ext.len() == n
            && self.em.ph.len() == 2 * links
            && self.em.absorb.len() == n
            && self.em.energy_density.len() == n;
        if already {
            return true;
        }
        let est = links
            .checked_mul(
                2 * std::mem::size_of::<u32>()
                    + 4 * std::mem::size_of::<f64>()
                    + 2 * std::mem::size_of::<f32>(),
            )
            .and_then(|b| {
                b.checked_add(n.checked_mul(std::mem::size_of::<f64>() + 2 * std::mem::size_of::<f32>())?)
            });
        if !self.check_mode_budget(est, "el campo electromagnético U(1) dinámico") {
            return false;
        }
        if !self.ensure_em_static_buffers() {
            return false;
        }
        let fail = |this: &mut Self| {
            this.em.e = Vec::new();
            this.em.j = Vec::new();
            this.em.j_ext = Vec::new();
            this.em.rho_ext = Vec::new();
            this.em.absorb = Vec::new();
            this.set_message("Memoria insuficiente para asignar los búferes dinámicos de U(1).");
        };
        if self.em.e.len() != links {
            let Some(v) = crate::util::try_alloc_vec(links, 0.0f64) else {
                fail(self);
                return false;
            };
            self.em.e = v;
        }
        if self.em.j.len() != links {
            let Some(v) = crate::util::try_alloc_vec(links, 0.0f64) else {
                fail(self);
                return false;
            };
            self.em.j = v;
        }
        if self.em.j_ext.len() != links {
            let Some(v) = crate::util::try_alloc_vec(links, 0.0f64) else {
                fail(self);
                return false;
            };
            self.em.j_ext = v;
        }
        if self.em.rho_ext.len() != n {
            let Some(v) = crate::util::try_alloc_vec(n, 0.0f64) else {
                fail(self);
                return false;
            };
            self.em.rho_ext = v;
        }
        if self.em.absorb.len() != n {
            let Some(v) = crate::util::try_alloc_vec(n, 0.0f32) else {
                fail(self);
                return false;
            };
            self.em.absorb = v;
        }
        true
    }

    /// Reserva de forma diferida los búferes del campo electromagnético U(1) según el modo activo:
    /// en `em.mode == 1` (estático sin Higgs/SM/fotón oscuro) evita reservar los búferes dinámicos.
    pub(crate) fn ensure_em_buffers(&mut self) -> bool {
        let need_dynamic = self.em.mode == 2 || self.higgs.mode > 0 || self.sm.active || self.em.dp_active;
        if need_dynamic {
            self.ensure_em_full_buffers()
        } else {
            self.ensure_em_static_buffers()
        }
    }

    /// Libera los búferes pesados de U(1) cuando EM queda desactivado sin Higgs ni SM ni fotón oscuro.
    pub(crate) fn release_em_buffers(&mut self) {
        self.em.a = Vec::new();
        self.em.e = Vec::new();
        self.em.j = Vec::new();
        self.em.j_ext = Vec::new();
        self.em.has_j_ext = false;
        self.em.rho_ext = Vec::new();
        self.em.has_ext = false;
        self.em.ph = Vec::new();
        self.em.invalidate_phases();
        self.em.absorb = Vec::new();
        self.em.has_absorb = false;
        self.em.energy_density = Vec::new();
        self.em.markers = Vec::new();
        self.em.cbuf = Vec::new();
        if !self.em.dp_active {
            self.em.dp_a = Vec::new();
            self.em.dp_e = Vec::new();
            self.em.dp_force = Vec::new();
        }
        if self.em.mode == 0 && self.ncol <= 1 && self.higgs.mode == 0 && !self.sm.active && !self.em.dp_active {
            self.em.nbp = Vec::new();
            self.em.nbm = Vec::new();
        }
    }

    /// Vecino r ± â (usa la tabla precalculada si existe; si no, envuelve directamente en el toro).
    #[inline(always)]
    pub(crate) fn nb(&self, i: usize, axis: usize, dir: i32) -> usize {
        let idx = axis * self.n + i;
        if dir > 0 {
            if let Some(&v) = self.em.nbp.get(idx) {
                return v as usize;
            }
        } else if let Some(&v) = self.em.nbm.get(idx) {
            return v as usize;
        }
        let (x, y, z) = self.coords(i);
        match axis {
            0 => {
                let nx = if dir > 0 {
                    if x + 1 == self.w { 0 } else { x + 1 }
                } else if x == 0 {
                    self.w - 1
                } else {
                    x - 1
                };
                self.idx(nx, y, z)
            }
            1 => {
                let ny = if dir > 0 {
                    if y + 1 == self.h { 0 } else { y + 1 }
                } else if y == 0 {
                    self.h - 1
                } else {
                    y - 1
                };
                self.idx(x, ny, z)
            }
            _ => {
                let nz = if dir > 0 {
                    if z + 1 == self.d { 0 } else { z + 1 }
                } else if z == 0 {
                    self.d - 1
                } else {
                    z - 1
                };
                self.idx(x, y, nz)
            }
        }
    }

    /// Acumula en `force` la fuerza magnética `Σ_b [P_ab(r) − P_ab(r − b̂)]` evaluando cada
    /// plaqueta única `(a < b)` una sola vez por celda y repartiendo sus cuatro aportes.
    pub(crate) fn accumulate_curl_b(&self, field: &[f64], force: &mut [f64], compact: bool, q: f64) {
        let n = self.n;
        let dim = self.dim;
        force[..dim * n].fill(0.0);
        for a in 0..dim {
            let a_off = a * n;
            for b in (a + 1)..dim {
                let b_off = b * n;
                for i in 0..n {
                    let ia = self.nb(i, a, 1);
                    let ib = self.nb(i, b, 1);
                    let bb = field[a_off + i] + field[b_off + ia] - field[a_off + ib] - field[b_off + i];
                    let p = if compact { (q * bb).sin() / q } else { bb };
                    force[a_off + i] += p;
                    force[b_off + ia] += p;
                    force[a_off + ib] -= p;
                    force[b_off + i] -= p;
                }
            }
        }
    }

    /// B_ab(r) de la plaqueta (a, b) con esquina en r para un potencial dado.
    #[inline(always)]
    pub(crate) fn plaquette_b_from(&self, field: &[f64], i: usize, a: usize, b: usize) -> f64 {
        let n = self.n;
        let ia = self.nb(i, a, 1);
        let ib = self.nb(i, b, 1);
        field[a * n + i] + field[b * n + ia] - field[a * n + ib] - field[b * n + i]
    }

    /// B_ab(r) de la plaqueta (a, b) con esquina en r.
    #[inline(always)]
    pub(crate) fn plaquette_b(&self, i: usize, a: usize, b: usize) -> f64 {
        if self.em.a.len() < self.dim * self.n {
            return 0.0;
        }
        self.plaquette_b_from(&self.em.a, i, a, b)
    }

    pub(crate) fn em_refresh_phases(&mut self) {
        if !self.ensure_em_static_buffers() {
            return;
        }
        let q = self.em.q;
        let links = self.dim * self.n;
        for l in 0..links {
            let (sn, cs) = (q * self.em.a[l]).sin_cos();
            self.em.ph[2 * l] = cs as f32;
            self.em.ph[2 * l + 1] = sn as f32;
        }
        self.em.ph_valid = true;
    }

    /// Corrientes de la materia (Grover) tras la moneda y antes del desplazamiento:
    /// J_a(r) = |ψ_{+a}(r)|² − |ψ_{−a}(r + â)|².
    fn grover_currents<const NC: usize>(&mut self) {
        let stride = 2 * NC;
        let n = self.n;
        // canales que avanzan en +a y en −a: x: E(3)/W(2); y: S(1)/N(0); z: B(5)/F(4)
        let plus = [3usize, 1, 5];
        let minus = [2usize, 0, 4];
        for a in 0..self.dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                let bp = i * stride + 2 * plus[a];
                let bm = ip * stride + 2 * minus[a];
                let p = &self.buffer_read;
                let jp = (p[bp] as f64).powi(2) + (p[bp + 1] as f64).powi(2);
                let jm = (p[bm] as f64).powi(2) + (p[bm + 1] as f64).powi(2);
                self.em.j[a * n + i] = jp - jm;
            }
        }
    }

    /// Desplazamiento *gather* con las fases de Peierls: lo que avanza en el sentido del enlace
    /// toma e^{+iqA}, lo que va en contra, e^{−iqA}.
    pub(crate) fn shift_pass_u1<const NC: usize>(&mut self) {
        let stride = 2 * NC;
        let (w, h, d) = (self.w, self.h, self.d);
        let n = self.n;
        let cap = self.e_cap;
        self.cap_stack.clear();
        let ph = std::mem::take(&mut self.em.ph);
        {
            let src = &self.buffer_read;
            let dst = &mut self.buffer_write;
            let mul = |dst: &mut [f32], o: usize, s: &[f32], so: usize, c: f32, sn: f32| {
                let (re, im) = (s[so], s[so + 1]);
                dst[o] = re * c - im * sn;
                dst[o + 1] = re * sn + im * c;
            };
            let cap_hi = cap * (1.0 + crate::walk::CAP_TOLERANCE);
            let check_cap = cap > 0.0 && cap_hi.is_finite() && self.cap_flag.len() >= n;
            let has_walls = self.has_walls && self.wall.len() >= n;
            for z in 0..d {
                let zm = if z == 0 { d - 1 } else { z - 1 };
                let zp = if z + 1 == d { 0 } else { z + 1 };
                let z_base = z * h;
                let zm_base = zm * h;
                let zp_base = zp * h;
                for y in 0..h {
                    let ym = if y == 0 { h - 1 } else { y - 1 };
                    let yp = if y + 1 == h { 0 } else { y + 1 };
                    let row = (z_base + y) * w;
                    let row_yp = (z_base + yp) * w;
                    let row_ym = (z_base + ym) * w;
                    let row_zp = (zp_base + y) * w;
                    let row_zm = (zm_base + y) * w;
                    let mut step_cell = |x: usize, xm: usize, xp: usize| {
                        let i = row + x;
                        let b = i * stride;
                        // N(0) ← (x, y+1) con e^{−iqA_y(r)}
                        let ly = n + i;
                        mul(dst, b, src, (row_yp + x) * stride, ph[2 * ly], -ph[2 * ly + 1]);
                        // S(1) ← (x, y−1) con e^{+iqA_y(x, y−1)}
                        let i_ym = row_ym + x;
                        let l_ym = n + i_ym;
                        mul(dst, b + 2, src, i_ym * stride + 2, ph[2 * l_ym], ph[2 * l_ym + 1]);
                        // W(2) ← (x+1, y) con e^{−iqA_x(r)}
                        mul(dst, b + 4, src, (row + xp) * stride + 4, ph[2 * i], -ph[2 * i + 1]);
                        // E(3) ← (x−1, y) con e^{+iqA_x(x−1, y)}
                        let i_xm = row + xm;
                        mul(dst, b + 6, src, i_xm * stride + 6, ph[2 * i_xm], ph[2 * i_xm + 1]);
                        if NC == 6 {
                            let lz = 2 * n + i;
                            mul(dst, b + 8, src, (row_zp + x) * stride + 8, ph[2 * lz], -ph[2 * lz + 1]);
                            let i_zm = row_zm + x;
                            let l_zm = 2 * n + i_zm;
                            mul(dst, b + 10, src, i_zm * stride + 10, ph[2 * l_zm], ph[2 * l_zm + 1]);
                        }
                        if check_cap && !(has_walls && self.wall[i] != 0) {
                            let e = crate::walk::pair_sum_sq::<NC>(&dst[b..b + stride]);
                            if e > cap_hi {
                                self.cap_stack.push_back(i as u32);
                                self.cap_flag[i] = 1;
                            }
                        }
                    };
                    if w == 1 {
                        step_cell(0, 0, 0);
                    } else {
                        step_cell(0, w - 1, 1);
                        for x in 1..(w - 1) {
                            step_cell(x, x - 1, x + 1);
                        }
                        step_cell(w - 1, w - 2, 0);
                    }
                }
            }
        }
        self.em.ph = ph;
        std::mem::swap(&mut self.buffer_read, &mut self.buffer_write);
    }

    /// Paso de la materia de Grover con U(1): corrientes, desplazamiento con fases.
    pub(crate) fn grover_u1_step<const NC: usize>(&mut self) {
        if !self.ensure_em_buffers() {
            return;
        }
        if self.em.mode == 2 {
            self.grover_currents::<NC>();
        }
        if !self.em.ph_valid {
            self.em_refresh_phases();
        }
        if self.em.ph.len() < 2 * self.dim * self.n {
            return;
        }
        self.shift_pass_u1::<NC>();
    }

    /// Dinámica del campo tras el paso de la materia (y, con U(1) estático, el E uniforme externo).
    pub(crate) fn em_after_step(&mut self) {
        if self.em.mode == 0 {
            return;
        }
        if !self.ensure_em_buffers() {
            return;
        }
        let n = self.n;
        let dim = self.dim;
        match self.em.mode {
            1 => {
                let ue = self.em.uniform_e;
                if ue.iter().any(|v| *v != 0.0) {
                    for (a, &ue_a) in ue.iter().enumerate().take(dim) {
                        if ue_a != 0.0 {
                            for v in self.em.a[a * n..(a + 1) * n].iter_mut() {
                                *v -= ue_a;
                            }
                        }
                    }
                    self.em.invalidate_phases();
                }
            }
            2 => {
                let q = self.em.q;
                let links = dim * n;
                for (ev, &jv) in self.em.e.iter_mut().zip(&self.em.j).take(links) {
                    *ev -= q * jv;
                }
                if self.em.has_j_ext {
                    let f = if self.em.j_ext_omega != 0.0 { (self.em.j_ext_omega * self.t as f64).sin() } else { 1.0 };
                    let f = if self.em.j_ext_ramp > 0 { f * (self.t as f64 / self.em.j_ext_ramp as f64).min(1.0) } else { f };
                    for (ev, &jv) in self.em.e.iter_mut().zip(&self.em.j_ext).take(links) {
                        *ev -= f * jv;
                    }
                }
                self.maxwell_substeps();
                self.em.invalidate_phases();
            }
            _ => {}
        }
    }

    /// s subpasos de Maxwell (rotacional, A ← A − E/s), con el amortiguamiento dentro de cada uno.
    /// Si el fotón oscuro U(1)_D está activo (Fase 14), evoluciona el hamiltoniano exacto acoplado
    /// con mezcla cinética ε y masa m_A', conservando exactamente la ley de Gauss visible.
    pub(crate) fn maxwell_substeps(&mut self) {
        if !self.ensure_em_full_buffers() {
            return;
        }
        if self.em.dp_active {
            self.maxwell_dark_photon_substeps();
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        let s = self.em.substeps.max(1);
        let ks = self.em.kappa / s as f64;
        let inv_s = 1.0 / s as f64;
        let compact = self.em.compact && self.em.q.abs() >= 1e-15;
        let q = self.em.q;
        let mut force = std::mem::take(&mut self.em.j); // la corriente ya se usó: búfer de trabajo
        force.resize(links, 0.0);
        let damp = if self.em.damp_outside { 1.0 } else { 1.0 - self.em.eta };
        for _ in 0..s {
            self.accumulate_curl_b(&self.em.a, &mut force, compact, q);
            for (ev, &fv) in self.em.e.iter_mut().zip(&force).take(links) {
                *ev = (*ev + ks * fv) * damp;
            }
            if self.em.has_absorb {
                for a in 0..dim {
                    for i in 0..n {
                        let f = 1.0 - self.em.absorb[i] as f64;
                        self.em.e[a * n + i] *= f;
                        self.em.a[a * n + i] *= f;
                    }
                }
            }
            for (av, &ev) in self.em.a.iter_mut().zip(&self.em.e).take(links) {
                *av -= ev * inv_s;
            }
        }
        if self.em.damp_outside && self.em.eta > 0.0 {
            let f = 1.0 - self.em.eta;
            for ev in self.em.e.iter_mut().take(links) {
                *ev *= f;
            }
        }
        force.fill(0.0);
        self.em.j = force;
    }

    /// Garantiza estabilidad CFL del leapfrog acoplado del fotón oscuro:
    /// `dt_sub² · (4·dim·κ + m_A'² / (1 − ε²)) ≤ 3.2 < 4.0`.
    /// Primero sube `substeps` hasta 4 si es necesario y, si aún excede el límite, acota `dp_mass`.
    fn enforce_dark_photon_cfl(&mut self) {
        if !self.em.dp_active {
            return;
        }
        const CFL_LIMIT: f64 = 3.2;
        self.em.dp_eps = crate::util::clamp_finite(self.em.dp_eps, -0.99, 0.99, 0.0);
        self.em.dp_mass = if self.em.dp_mass.is_finite() { self.em.dp_mass.max(0.0) } else { 0.0 };
        let one_minus_e2 = (1.0 - self.em.dp_eps * self.em.dp_eps).max(1e-6);
        let w2_em = 4.0 * self.dim as f64 * self.em.kappa;
        let w2_m = self.em.dp_mass * self.em.dp_mass / one_minus_e2;
        let w2 = w2_em + w2_m;
        let s0 = self.em.substeps.max(1);
        if w2 > CFL_LIMIT * (s0 as f64) * (s0 as f64) {
            let s_req = if w2.is_finite() {
                (w2 / CFL_LIMIT).sqrt().ceil().clamp(1.0, 4.0) as u32
            } else {
                4
            };
            // Nunca reducir `self.em.substeps` por debajo de `s0` (protege límites CFL más estrictos).
            self.em.substeps = s0.max(s_req);
        }
        let sf = self.em.substeps.max(1) as f64;
        let budget = (CFL_LIMIT * sf * sf - w2_em).max(0.0);
        let max_mass = (budget * one_minus_e2).sqrt();
        if !self.em.dp_mass.is_finite() || self.em.dp_mass > max_mass {
            self.em.dp_mass = max_mass;
        }
    }

    /// Subpasos de Maxwell acoplados a un fotón oscuro U(1)_D con mezcla cinética ε y masa m_A':
    /// H = (E² + E_D² − 2ε·E·E_D)/(2(1−ε²)) + (κ/2)(B² + B_D² + 2ε·B·B_D) + (m_A'²/2)·A_D².
    /// La divergencia del rotacional es idénticamente nula, por lo que div E = q·ρ + ρ_ext sigue exacta.
    fn maxwell_dark_photon_substeps(&mut self) {
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        let eps = self.em.dp_eps.clamp(-0.99, 0.99);
        let inv = 1.0 / (1.0 - eps * eps);
        let m2 = self.em.dp_mass * self.em.dp_mass;
        let w2 = 4.0 * dim as f64 * self.em.kappa + m2 * inv;
        let s_cfl = if w2.is_finite() && w2 > 0.0 {
            ((w2 / 3.2).sqrt().ceil() as u32).clamp(1, 64)
        } else {
            1
        };
        let s = self.em.substeps.max(s_cfl);
        let dt = 1.0 / s as f64;
        let ks = self.em.kappa * dt;
        let q = self.em.q;
        let compact = self.em.compact && q.abs() >= 1e-15;
        let mut force_v = std::mem::take(&mut self.em.j);
        let mut force_d = std::mem::take(&mut self.em.dp_force);
        force_v.resize(links, 0.0);
        force_d.resize(links, 0.0);
        let damp = if self.em.damp_outside { 1.0 } else { 1.0 - self.em.eta };
        for _ in 0..s {
            force_v[..links].fill(0.0);
            force_d[..links].fill(0.0);
            for a in 0..dim {
                let a_off = a * n;
                for b in (a + 1)..dim {
                    let b_off = b * n;
                    for i in 0..n {
                        let ia = self.nb(i, a, 1);
                        let ib = self.nb(i, b, 1);
                        let bv = self.em.a[a_off + i] + self.em.a[b_off + ia] - self.em.a[a_off + ib] - self.em.a[b_off + i];
                        let bd = self.em.dp_a[a_off + i] + self.em.dp_a[b_off + ia] - self.em.dp_a[a_off + ib] - self.em.dp_a[b_off + i];
                        // Acción visible compacta (1 - cos(q B_v))/q² cuando `compact` está activo + mezcla lineal ε B_v B_D
                        let pv = if compact { (q * bv).sin() / q } else { bv };
                        let fv_p = pv + eps * bd;
                        let fd_p = bd + eps * bv;
                        force_v[a_off + i] += fv_p;
                        force_v[b_off + ia] += fv_p;
                        force_v[a_off + ib] -= fv_p;
                        force_v[b_off + i] -= fv_p;
                        force_d[a_off + i] += fd_p;
                        force_d[b_off + ia] += fd_p;
                        force_d[a_off + ib] -= fd_p;
                        force_d[b_off + i] -= fd_p;
                    }
                }
            }
            for l in 0..links {
                self.em.e[l] = (self.em.e[l] + ks * force_v[l]) * damp;
                self.em.dp_e[l] = (self.em.dp_e[l] + ks * force_d[l] + dt * m2 * self.em.dp_a[l]) * damp;
            }
            if self.em.has_absorb {
                for a in 0..dim {
                    for i in 0..n {
                        let f = 1.0 - self.em.absorb[i] as f64;
                        let l = a * n + i;
                        self.em.e[l] *= f;
                        self.em.a[l] *= f;
                        self.em.dp_e[l] *= f;
                        self.em.dp_a[l] *= f;
                    }
                }
            }
            for l in 0..links {
                let ev = self.em.e[l];
                let ed = self.em.dp_e[l];
                self.em.a[l] -= dt * inv * (ev - eps * ed);
                self.em.dp_a[l] -= dt * inv * (ed - eps * ev);
            }
        }
        if self.em.damp_outside && self.em.eta > 0.0 {
            let f = 1.0 - self.em.eta;
            for l in 0..links {
                self.em.e[l] *= f;
                self.em.dp_e[l] *= f;
            }
        }
        force_v.fill(0.0);
        self.em.j = force_v;
        self.em.dp_force = force_d;
    }

    /// Anota un reparto del tope como corriente en el enlace por el que pasa (§2.5).
    pub(crate) fn em_book(&mut self, from: usize, to: usize, axis: usize, dir: i32, amount: f64) {
        if !self.ensure_em_full_buffers() {
            return;
        }
        let n = self.n;
        let q = self.em.q;
        if dir > 0 {
            // de r a r + â: corriente +amount en el enlace r → r + â
            self.em.e[axis * n + from] -= q * amount;
        } else {
            // de r a r − â: corriente −amount en el enlace (r − â) → r
            self.em.e[axis * n + to] += q * amount;
        }
    }

    /// Resuelve in-place −∇²_red φ = Re(buf) − ⟨Re(buf)⟩ en el toro (salida en `buf[i].re`).
    pub(crate) fn poisson_solve_torus_inplace(&self, buf: &mut [Complex<f64>], fft: &mut FftN) {
        let n = self.n;
        if n == 0 || buf.len() < n {
            return;
        }
        let mean = buf[..n].iter().map(|z| z.re).sum::<f64>() / n as f64;
        for bi in &mut buf[..n] {
            *bi = Complex::new(bi.re - mean, 0.0);
        }
        fft.forward(&mut buf[..n]);
        for (i, bi) in buf.iter_mut().enumerate().take(n) {
            let (x, y, z) = self.coords(i);
            let mut lam = 2.0 * (1.0 - (2.0 * PI * x as f64 / self.w as f64).cos())
                + 2.0 * (1.0 - (2.0 * PI * y as f64 / self.h as f64).cos());
            if self.dim == 3 {
                lam += 2.0 * (1.0 - (2.0 * PI * z as f64 / self.d as f64).cos());
            }
            *bi = if lam > 1e-12 { *bi / lam } else { Complex::new(0.0, 0.0) };
        }
        fft.inverse(&mut buf[..n]);
    }

    /// Resuelve −∇²_red φ = src (media nula) y suma −∇φ a E (diferencias hacia delante en los enlaces).
    pub(crate) fn em_add_gradient_field(&mut self, src: &[f64]) {
        if !self.ensure_em_full_buffers() {
            return;
        }
        let n = self.n;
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
        for (dst, &s) in buf.iter_mut().zip(src).take(n) {
            *dst = Complex::new(s, 0.0);
        }
        self.poisson_solve_torus_inplace(&mut buf, &mut fft);
        for a in 0..self.dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                self.em.e[a * n + i] -= buf[ip].re - buf[i].re;
            }
        }
        self.em.cbuf = buf;
        self.fft = Some(fft);
    }

    /// Densidad de la materia para la ley de Gauss (f64).
    pub(crate) fn matter_density_f64(&self, i: usize) -> f64 {
        if self.sw.active {
            return self.sw_density(i);
        }
        let stride = self.stride();
        let b = i * stride;
        if b + stride > self.buffer_read.len() {
            return 0.0;
        }
        let mut e = 0.0f64;
        for &v in &self.buffer_read[b..b + stride] {
            let vf = v as f64;
            e += vf * vf;
        }
        e
    }

    /// Inicializa E con la ley de Gauss de la materia (y de las cargas externas) y pone A = 0.
    pub(crate) fn em_init_gauss(&mut self) {
        if !self.ensure_em_full_buffers() {
            return;
        }
        let n = self.n;
        self.em.e.fill(0.0);
        self.em.a.fill(0.0);
        let q = self.em.q;
        let Some(mut src) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
            return;
        };
        for (i, dst) in src.iter_mut().enumerate() {
            *dst = q * self.matter_density_f64(i);
        }
        if self.em.has_ext {
            for (s, &r) in src.iter_mut().zip(&self.em.rho_ext).take(n) {
                *s += r;
            }
        }
        self.em_add_gradient_field(&src);
        self.em.invalidate_phases();
    }

    pub(crate) fn em_gauss_residual(&self) -> f64 {
        let n = self.n;
        if self.em.e.len() < self.dim * n || self.em.rho_ext.len() < n {
            return 0.0;
        }
        let q = self.em.q;
        let mut rho_mean = 0.0;
        let mut ext_mean = 0.0;
        for i in 0..n {
            rho_mean += self.matter_density_f64(i);
            ext_mean += self.em.rho_ext[i];
        }
        rho_mean /= n as f64;
        ext_mean /= n as f64;
        let mut worst = 0.0f64;
        for i in 0..n {
            let mut div = 0.0;
            for a in 0..self.dim {
                let im = self.nb(i, a, -1);
                div += self.em.e[a * n + i] - self.em.e[a * n + im];
            }
            let r = div - q * (self.matter_density_f64(i) - rho_mean) - (self.em.rho_ext[i] - ext_mean);
            worst = crate::util::max_propagating_nan(worst, r.abs());
        }
        worst
    }

    /// Transformación gauge aleatoria para el campo de Higgs no abeliano:
    /// - modo 2 (doblete SU(2)×U(1)_Y): Φ, Π → e^{iqχ} Ω Φ, U → Ω(r+â) U Ω(r)†, Ẽ → Ad(Ω) Ẽ,
    ///   A → A + χ(r+â) − χ(r), G_ref^{SU(2)} → Ad(Ω) G_ref^{SU(2)}.
    /// - modo 3 (adjunto SU(2)): Φ, Π → Ad(Ω) Φ, U → Ω(r+â) U Ω(r)†, Ẽ → Ad(Ω) Ẽ,
    ///   G_ref → Ad(Ω) G_ref.
    fn apply_higgs_nonabelian_gauge(&mut self, amplitude: f32, seed: u32) {
        if !amplitude.is_finite() || (self.higgs.mode != 2 && self.higgs.mode != 3) {
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let ng = self.ym.ng;
        if self.ym.n != 2 || ng != 3 || self.ym.u.len() < 8 * dim * n || self.ym.e.len() < 3 * dim * n {
            return;
        }
        let amp = amplitude as f64;
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x4166_6A06);
        let Some(mut omegas) = crate::util::try_alloc_vec(n, crate::sun::Mat::identity(2)) else {
            self.set_message("Memoria insuficiente para la transformación gauge.");
            return;
        };
        for slot in &mut omegas {
            *slot = self.ym.alg.exp_minus_i(&[-amp * rng.gauss(), -amp * rng.gauss(), -amp * rng.gauss()]);
        }
        let mut tmp = [0.0f64; 8];
        if self.higgs.mode == 2 {
            if !self.ensure_em_buffers() || self.em.a.len() < dim * n {
                return;
            }
            if self.higgs.phi.len() < 4 * n || self.higgs.pi.len() < 4 * n {
                return;
            }
            let Some(mut chi) = crate::util::try_alloc_vec(n, 0.0f64) else {
                self.set_message("Memoria insuficiente para la transformación gauge.");
                return;
            };
            for slot in &mut chi {
                *slot = amp * rng.gauss();
            }
            let q = self.em.q;
            let rot_doublet = |buf: &mut [f64]| {
                for (i, (&om, &ch)) in omegas.iter().zip(&chi).enumerate() {
                    let ph = Complex::from_polar(1.0, q * ch);
                    let v = [
                        Complex::new(buf[4 * i], buf[4 * i + 1]) * ph,
                        Complex::new(buf[4 * i + 2], buf[4 * i + 3]) * ph,
                        Complex::new(0.0, 0.0),
                    ];
                    let r = om.apply(&v);
                    buf[4 * i] = r[0].re;
                    buf[4 * i + 1] = r[0].im;
                    buf[4 * i + 2] = r[1].re;
                    buf[4 * i + 3] = r[1].im;
                }
            };
            rot_doublet(&mut self.higgs.phi);
            rot_doublet(&mut self.higgs.pi);
            if self.higgs.has_pins && self.higgs.pin_val.len() >= 4 * n {
                rot_doublet(&mut self.higgs.pin_val);
            }
            for a in 0..dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    self.em.a[a * n + i] += chi[ip] - chi[i];
                }
            }
            if self.higgs.g_ref.len() >= 4 * n {
                for (i, om) in omegas.iter().enumerate() {
                    let x = self.ym.alg.combine(&self.higgs.g_ref[4 * i..4 * i + 3]);
                    let ad = om.mul(&x).mul_dag(om);
                    self.ym.alg.components(&ad, &mut tmp);
                    self.higgs.g_ref[4 * i..4 * i + 3].copy_from_slice(&tmp[..3]);
                }
            }
        } else {
            if self.higgs.phi.len() < 3 * n || self.higgs.pi.len() < 3 * n {
                return;
            }
            let alg = &self.ym.alg;
            let rot_adj = |buf: &mut [f64], tmp: &mut [f64; 8]| {
                for (i, om) in omegas.iter().enumerate() {
                    let x = alg.combine(&buf[3 * i..3 * i + 3]);
                    let ad = om.mul(&x).mul_dag(om);
                    alg.components(&ad, tmp);
                    buf[3 * i..3 * i + 3].copy_from_slice(&tmp[..3]);
                }
            };
            rot_adj(&mut self.higgs.phi, &mut tmp);
            rot_adj(&mut self.higgs.pi, &mut tmp);
            if self.higgs.has_pins && self.higgs.pin_val.len() >= 3 * n {
                rot_adj(&mut self.higgs.pin_val, &mut tmp);
            }
            if self.higgs.g_ref.len() >= 3 * n {
                rot_adj(&mut self.higgs.g_ref, &mut tmp);
            }
        }
        for a in 0..dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                let l = a * n + i;
                let u = omegas[ip].mul(&self.ym.link(l)).mul_dag(&omegas[i]);
                self.ym.set_link(l, &u);
                let x = self.ym.alg.combine(&self.ym.e[l * 3..l * 3 + 3]);
                let ad = omegas[i].mul(&x).mul_dag(&omegas[i]);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.e[l * 3..l * 3 + 3].copy_from_slice(&tmp[..3]);
            }
        }
        self.em.invalidate_phases();
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.9: 0 = desactivado, 1 = estático (A fijo), 2 = dinámico (Maxwell). κ ≤ s²/dim (se limita).
    /// Al pasar a dinámico, E se inicializa con la ley de Gauss (FFT) y A = 0.
    pub fn set_em(&mut self, mode: u32, q: f32, kappa: f32) {
        self.message.clear();
        if self.sm.active {
            // el modelo estándar fija su U(1)_Y (q = g′/2 para el Higgs, κ = 0,25): se configura con set_scenario_sm
            return;
        }
        let mode = mode.min(2);
        if self.higgs.mode >= 1 && mode != 2 {
            self.set_message("Con el campo de Higgs activo el campo gauge debe permanecer dinámico (modo 2).");
            return;
        }
        let pure_sun = self.ncol > 1 && self.higgs.mode == 0 && !self.sm.active && !self.em.dp_active;
        if mode == 2 {
            if pure_sun {
                if !self.ensure_nb_tables() {
                    return;
                }
                self.release_em_buffers();
            } else if !self.ensure_em_full_buffers() {
                return;
            }
        } else if mode == 1 {
            if pure_sun {
                if !self.ensure_nb_tables() {
                    return;
                }
                self.release_em_buffers();
            } else {
                if !self.ensure_em_static_buffers() {
                    return;
                }
                if self.higgs.mode == 0 && !self.sm.active && !self.em.dp_active {
                    self.em.e = Vec::new();
                    self.em.j = Vec::new();
                    self.em.j_ext = Vec::new();
                    self.em.has_j_ext = false;
                    self.em.rho_ext = Vec::new();
                    self.em.has_ext = false;
                    self.em.absorb = Vec::new();
                    self.em.has_absorb = false;
                }
            }
        }
        let q_old = self.em.q;
        if q.is_finite() {
            if self.higgs.mode == 2 {
                // Mantener la invariante q = g'/2 del doblete electrodébil.
                self.higgs.gp = (2.0 * q as f64).clamp(-10.0, 10.0);
                self.em.q = 0.5 * self.higgs.gp;
            } else {
                self.em.q = (q as f64).clamp(-1e3, 1e3);
            }
        }
        // Cambiar q en modo dinámico cambia la ley de Gauss: se corrige E con el campo de Gauss
        // de Δq·(ρ − ⟨ρ⟩) (U(1)) o se toma la nueva referencia (SU(N)), sin tocar B ni la radiación.
        if self.higgs.mode == 0 && self.em.mode == 2 && mode == 2 && self.em.q != q_old {
            if self.ncol > 1 {
                self.ym_store_gauss_ref();
            } else {
                let dq = self.em.q - q_old;
                if let Some(mut src) = crate::util::try_alloc_vec(self.n, 0.0f64) {
                    for (i, slot) in src.iter_mut().enumerate().take(self.n) {
                        *slot = dq * self.matter_density_f64(i);
                    }
                    self.em_add_gradient_field(&src);
                } else {
                    self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
                }
                self.em.invalidate_phases();
            }
        }
        let prev_kappa = self.em.kappa;
        let prev_lambda = self.higgs.lambda;
        if kappa.is_finite() {
            let s = self.em.substeps.max(1) as f64;
            self.em.kappa = (kappa as f64).clamp(0.0, s * s / self.dim as f64);
        }
        let was = self.em.mode;
        self.em.mode = mode;
        if self.higgs.mode > 0 {
            self.higgs_enforce_cfl();
            self.higgs_store_gauss_ref();
        } else if mode == 2 && was != 2 {
            if self.ncol > 1 {
                self.ym_init_gauss();
            } else {
                self.em_init_gauss();
            }
        }
        if self.bos.record && (self.em.mode != 2 || self.em.kappa != prev_kappa || self.higgs.lambda != prev_lambda) {
            self.bos.record = false;
        }
        if mode == 0 {
            self.em.uniform_e = [0.0; 3];
            if self.higgs.mode == 0 && !self.sm.active && !self.em.dp_active {
                self.release_em_buffers();
            }
        }
        if self.em.dp_active {
            self.enforce_dark_photon_cfl();
        }
        self.em.invalidate_phases();
    }

    pub fn em_mode(&self) -> u32 {
        self.em.mode
    }
    pub fn em_q(&self) -> f64 {
        self.em.q
    }
    pub fn em_kappa(&self) -> f64 {
        self.em.kappa
    }

    /// §2.9: subpasos del campo, s ∈ 1–4. La velocidad de los fotones sigue siendo √κ.
    pub fn set_field_substeps(&mut self, s: u32) {
        if self.sm.active {
            return;
        }
        let prev_substeps = self.em.substeps;
        let prev_kappa = self.em.kappa;
        let prev_lambda = self.higgs.lambda;
        self.em.substeps = s.clamp(1, 4);
        let sf = self.em.substeps as f64;
        self.em.kappa = self.em.kappa.min(sf * sf / self.dim as f64);
        if self.higgs.mode > 0 {
            self.higgs_enforce_cfl();
        }
        if self.bos.record
            && (self.em.substeps != prev_substeps || self.em.kappa != prev_kappa || self.higgs.lambda != prev_lambda)
        {
            self.bos.record = false;
        }
        if self.em.dp_active {
            self.enforce_dark_photon_cfl();
        }
    }

    pub fn field_substeps(&self) -> u32 {
        self.em.substeps
    }

    /// Amortiguamiento η de E (y, con el Higgs, de π) dentro de cada subpaso; 0 = conservativo.
    pub fn set_relaxation(&mut self, eta: f32) {
        if eta.is_finite() {
            self.em.eta = (eta as f64).clamp(0.0, 1.0);
        }
    }

    /// Tubo de flujo Φ en la plaqueta (x, y) con su compensador −Φ en (x, y + H/2) y la cuerda de
    /// Dirac entre ellos (A_x = −Φ en los enlaces que la cruzan). En 3D, en todos los planos z.
    pub fn add_flux_tube(&mut self, x: i32, y: i32, flux: f32) {
        if !flux.is_finite() || self.h < 2 {
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let x0 = crate::util::wrap_i(x, self.w);
        let y0 = crate::util::wrap_i(y, self.h);
        let q = if self.em.q != 0.0 { self.em.q } else { 1.0 };
        let flux = (flux as f64).clamp(-1e6, 1e6);
        let a_val = -flux / q;
        for z in 0..self.d {
            for dy in 1..=self.h / 2 {
                let yy = (y0 + dy) % self.h;
                let i = self.idx(x0, yy, z);
                self.em.a[i] += a_val;
            }
        }
        if self.em.markers.len() + 6 <= 3 * 4096 {
            self.em.markers.push(x0 as f32 + 0.5);
            self.em.markers.push(y0 as f32 + 0.5);
            self.em.markers.push(1.0);
            self.em.markers.push(x0 as f32 + 0.5);
            self.em.markers.push(((y0 + self.h / 2) % self.h) as f32 + 0.5);
            self.em.markers.push(-1.0);
        }
        self.em.invalidate_phases();
    }

    /// B uniforme con n cuantos de flujo: q·B = 2πn/(W·H) por plaqueta, gauge de Landau
    /// A_y = B·x más A_x = −B·W·y en la costura x = W − 1 → 0. En 3D, en cada plano z.
    pub fn set_uniform_magnetic_field(&mut self, n_flux: i32) {
        if !self.ensure_em_static_buffers() {
            return;
        }
        let n = self.n;
        let (w, h) = (self.w, self.h);
        let q = if self.em.q != 0.0 { self.em.q } else { 1.0 };
        let b = 2.0 * PI * n_flux as f64 / (q * (w * h) as f64);
        for z in 0..self.d {
            for y in 0..h {
                for x in 0..w {
                    let i = self.idx(x, y, z);
                    self.em.a[n + i] += b * x as f64;
                    if x == w - 1 {
                        self.em.a[i] -= b * (w as f64) * y as f64;
                    }
                }
            }
        }
        self.em.invalidate_phases();
    }

    /// B por plaqueta del campo uniforme de n cuantos (q·B = 2πn/(W·H)).
    pub fn uniform_field_b(&self, n_flux: i32) -> f64 {
        let q = if self.em.q != 0.0 { self.em.q } else { 1.0 };
        2.0 * PI * n_flux as f64 / (q * (self.w * self.h) as f64)
    }

    /// Suma un E uniforme (el modo k = 0). Dinámico: se suma a E. Estático: es un campo externo
    /// que hace crecer A como −E·t (fuerza constante sin reacción).
    pub fn set_uniform_electric_field(&mut self, ex: f32, ey: f32, ez: f32) {
        if !(ex.is_finite() && ey.is_finite() && ez.is_finite()) {
            return;
        }
        let n = self.n;
        let v = [
            (ex as f64).clamp(-1e6, 1e6),
            (ey as f64).clamp(-1e6, 1e6),
            if self.dim == 3 { (ez as f64).clamp(-1e6, 1e6) } else { 0.0 },
        ];
        if self.em.mode == 2 {
            if !self.ensure_em_full_buffers() {
                return;
            }
            for (a, &va) in v.iter().enumerate().take(self.dim) {
                for slot in &mut self.em.e[a * n..(a + 1) * n] {
                    *slot += va;
                }
            }
        } else {
            self.em.uniform_e = v;
        }
    }

    /// Carga externa fija (gaussiana de σ = radius, total `charge`): un núcleo infinitamente
    /// pesado. Se suma −∇φ_ext a E y se guarda ρ_ext para el residuo de Gauss.
    pub fn add_static_charge(&mut self, x: i32, y: i32, z: i32, charge: f32, radius: f32) {
        if !(charge.is_finite() && radius.is_finite()) {
            return;
        }
        let charge = charge.clamp(-1e6, 1e6);
        if !self.ensure_em_full_buffers() {
            return;
        }
        let n = self.n;
        let sigma = (radius as f64).max(0.3);
        let c = self.wrap_cell(x, y, z);
        let (cx, cy, cz) = self.coords(c);
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let Some(mut src) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para asignar el perfil de carga externa.");
            return;
        };
        let mut tot = 0.0;
        for (i, dst) in src.iter_mut().enumerate().take(n) {
            let (px, py, pz) = self.coords(i);
            let dx = crate::util::min_image(px as f64 - cx as f64, dims[0]);
            let dy = crate::util::min_image(py as f64 - cy as f64, dims[1]);
            let dz = if self.dim == 3 { crate::util::min_image(pz as f64 - cz as f64, dims[2]) } else { 0.0 };
            let e = (-(dx * dx + dy * dy + dz * dz) / (2.0 * sigma * sigma)).exp();
            *dst = e;
            tot += e;
        }
        if tot <= 0.0 {
            return;
        }
        let s = charge as f64 / tot;
        for v in src.iter_mut() {
            *v *= s;
        }
        for (dst, &sv) in self.em.rho_ext.iter_mut().zip(&src).take(n) {
            *dst += sv;
        }
        self.em.has_ext = true;
        self.em_add_gradient_field(&src);
        if self.sm.active {
            self.sm_store_gauss_ref();
        } else if self.higgs.mode > 0 {
            self.higgs_store_gauss_ref();
        }
        if self.em.markers.len() + 3 <= 3 * 4096 {
            self.em.markers.push(cx as f32 + 0.5);
            self.em.markers.push(cy as f32 + 0.5);
            self.em.markers.push(if charge >= 0.0 { 2.0 } else { -2.0 });
        }
    }

    /// A = E = 0, sin cargas ni corrientes externas.
    pub fn clear_em(&mut self) {
        self.em.a.fill(0.0);
        self.em.e.fill(0.0);
        self.em.j.fill(0.0);
        self.em.rho_ext.fill(0.0);
        self.em.j_ext.fill(0.0);
        self.em.dp_a.fill(0.0);
        self.em.dp_e.fill(0.0);
        self.em.has_ext = false;
        self.em.has_j_ext = false;
        self.em.uniform_e = [0.0; 3];
        self.em.markers.clear();
        self.em.invalidate_phases();
        let links = self.dim * self.n;
        if self.ncol > 1 || self.sm.active || self.higgs.mode >= 2 {
            self.ym.reset_fields(links);
        }
        if self.sm.active {
            self.sm.ym3.reset_fields(links);
        }
        if self.sm.active {
            self.sm_store_gauss_ref();
        } else if self.higgs.mode > 0 {
            self.higgs_store_gauss_ref();
        } else if self.ncol > 1 {
            if self.em.mode == 2 {
                self.ym_init_gauss();
            }
        } else if self.em.mode == 2 {
            // En modo dinámico, E = 0 con materia cargada violaría la ley de Gauss: se reinicializa.
            self.em_init_gauss();
        }
    }

    /// Residuo de Gauss: max|div E − q(ρ − ⟨ρ⟩) − (ρ_ext − ⟨ρ_ext⟩)|.
    pub fn gauss_residual(&self) -> f64 {
        if self.higgs.mode != 0 {
            let r = self.higgs_gauss_residual_parts();
            return crate::util::max_propagating_nan(r[0], r[1]);
        }
        if self.em.mode == 0 {
            return 0.0;
        }
        if self.ncol > 1 {
            return self.ym_gauss_residual();
        }
        self.em_gauss_residual()
    }

    /// Energía del campo: ½Σ E(t−½)·E(t+½) + κ Σ B²/2 (o la compacta (1 − cos qB)/q²): la energía
    /// del leapfrog, con E(t+½) = E(t−½) + κ·F/s. Sin asignaciones temporales.
    pub fn em_energy(&mut self) -> f64 {
        if self.ncol > 1 {
            return self.ym_energy();
        }
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        if self.em.a.len() < links || self.em.e.len() < links {
            return 0.0;
        }
        let s = self.em.substeps.max(1) as f64;
        let sync = self.em.mode == 2;
        let q = self.em.q;
        let compact = self.em.compact && q.abs() >= 1e-15;
        let mut b2 = 0.0;
        let mut ef = 0.0;
        for a in 0..dim {
            let a_off = a * n;
            for b in (a + 1)..dim {
                let b_off = b * n;
                for i in 0..n {
                    let ia = self.nb(i, a, 1);
                    let ib = self.nb(i, b, 1);
                    let bb = self.em.a[a_off + i] + self.em.a[b_off + ia] - self.em.a[a_off + ib] - self.em.a[b_off + i];
                    b2 += if compact { 2.0 * (1.0 - (q * bb).cos()) / (q * q) } else { bb * bb };
                    if sync {
                        let p = if compact { (q * bb).sin() / q } else { bb };
                        ef += p * (self.em.e[a_off + i] + self.em.e[b_off + ia] - self.em.e[a_off + ib] - self.em.e[b_off + i]);
                    }
                }
            }
        }
        let e2_base: f64 = self.em.e.iter().take(links).map(|&e| e * e).sum();
        let e2 = if sync { e2_base + (self.em.kappa / s) * ef } else { e2_base };
        0.5 * e2 + 0.5 * self.em.kappa * b2
    }

    /// rms de E por enlace (el HUD avisa si crece de forma exponencial).
    /// rms de E por enlace (SU(N): |Ẽ| por enlace, sumando las componentes de color).
    pub fn em_e_rms(&self) -> f64 {
        if self.ncol > 1 {
            let s: f64 = self.ym.e.iter().map(|v| v * v).sum();
            return (s / (self.dim * self.n).max(1) as f64).sqrt();
        }
        let s: f64 = self.em.e.iter().map(|v| v * v).sum();
        (s / self.em.e.len().max(1) as f64).sqrt()
    }

    /// Densidad de energía del campo por celda (½|E|² de sus enlaces + κB²/2 o acción compacta de Wilson).
    pub fn compute_field_energy_density(&mut self) {
        if self.ncol > 1 {
            self.compute_colour_field_densities();
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let n = self.n;
        let q = self.em.q;
        let compact = self.em.compact && q.abs() >= 1e-15;
        let q2 = q * q;
        let has_e = self.em.e.len() >= self.dim * n;
        for i in 0..n {
            let mut s = 0.0;
            for a in 0..self.dim {
                if has_e {
                    s += 0.5 * self.em.e[a * n + i].powi(2);
                }
                for b in (a + 1)..self.dim {
                    let bb = self.plaquette_b(i, a, b);
                    s += if compact {
                        self.em.kappa * (1.0 - (q * bb).cos()) / q2
                    } else {
                        0.5 * self.em.kappa * bb * bb
                    };
                }
            }
            self.em.energy_density[i] = s as f32;
        }
    }

    pub fn field_energy_density_ptr(&self) -> *const f32 {
        if self.ncol > 1 {
            return crate::util::slice_ptr_or_null(&self.ym.energy_density);
        }
        crate::util::slice_ptr_or_null(&self.em.energy_density)
    }

    pub fn field_energy_density_len(&self) -> u32 {
        if self.ncol > 1 {
            return self.ym.energy_density.len() as u32;
        }
        self.em.energy_density.len() as u32
    }

    /// Transformación gauge aleatoria: despacha al grupo activo (SM, TWD, Higgs no abeliano, SU(N) o U(1)).
    pub fn apply_random_gauge_transform(&mut self, amplitude: f32, seed: u32) {
        if !amplitude.is_finite() {
            return;
        }
        if self.sm.active {
            self.sm_random_gauge(amplitude, seed);
            return;
        }
        if self.scenario_state.twd().is_some_and(|t| t.active) {
            self.twd_random_gauge(amplitude, seed);
            return;
        }
        if self.higgs.mode == 2 || self.higgs.mode == 3 {
            self.apply_higgs_nonabelian_gauge(amplitude, seed);
            return;
        }
        if self.ncol > 1 {
            self.ym_random_gauge(amplitude, seed);
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let n = self.n;
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x6A06E);
        let Some(mut chi) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para la transformación gauge.");
            return;
        };
        for v in &mut chi {
            *v = amplitude as f64 * rng.gauss();
        }
        let q = self.em.q;
        if self.higgs.mode == 1 && self.higgs.phi.len() >= 2 * n && self.higgs.pi.len() >= 2 * n {
            // φ → e^{iqχ}φ y π → e^{iqχ}π (la ley de Gauss y |φ| no cambian)
            let rot_u1 = |buf: &mut [f64]| {
                for (i, &ch) in chi.iter().enumerate() {
                    let (s, c) = (q * ch).sin_cos();
                    let (re, im) = (buf[2 * i], buf[2 * i + 1]);
                    buf[2 * i] = re * c - im * s;
                    buf[2 * i + 1] = re * s + im * c;
                }
            };
            rot_u1(&mut self.higgs.phi);
            rot_u1(&mut self.higgs.pi);
            if self.higgs.has_pins && self.higgs.pin_val.len() >= 2 * n {
                rot_u1(&mut self.higgs.pin_val);
            }
        }
        if self.sw.active {
            let st = 2 * self.sw_namp();
            let mut bufs = vec![std::mem::take(&mut self.sw.psi)];
            bufs.extend(std::mem::take(&mut self.sw.parts));
            for b in bufs.iter_mut() {
                for (i, &ch) in chi.iter().enumerate() {
                    let (s, c) = (q * ch).sin_cos();
                    for k in 0..st / 2 {
                        let (re, im) = (b[i * st + 2 * k], b[i * st + 2 * k + 1]);
                        b[i * st + 2 * k] = re * c - im * s;
                        b[i * st + 2 * k + 1] = re * s + im * c;
                    }
                }
            }
            self.sw.psi = bufs.remove(0);
            self.sw.parts = bufs;
            self.sw_mirror();
        } else if self.has_matter_read() {
            let stride = self.stride();
            let namp = self.namp();
            for (i, &ch) in chi.iter().enumerate() {
                let (s, c) = (q * ch).sin_cos();
                for k in 0..namp {
                    let re = self.buffer_read[i * stride + 2 * k] as f64;
                    let im = self.buffer_read[i * stride + 2 * k + 1] as f64;
                    self.buffer_read[i * stride + 2 * k] = (re * c - im * s) as f32;
                    self.buffer_read[i * stride + 2 * k + 1] = (re * s + im * c) as f32;
                }
            }
        }
        for a in 0..self.dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                self.em.a[a * n + i] += chi[ip] - chi[i];
            }
        }
        self.em.invalidate_phases();
    }

    /// Corriente externa fija en un enlace (axis 0/1/2): se resta de E en cada paso, como q·J.
    pub fn add_static_current(&mut self, x: i32, y: i32, z: i32, axis: u32, current: f32) {
        if !current.is_finite() {
            return;
        }
        if !self.ensure_em_full_buffers() {
            return;
        }
        let a = (axis as usize).min(self.dim - 1);
        let i = self.wrap_cell(x, y, z);
        self.em.j_ext[a * self.n + i] += (current as f64).clamp(-1e6, 1e6);
        self.em.has_j_ext = true;
    }

    /// Las corrientes externas se encienden linealmente durante `steps` pasos desde t = 0 (0 = de golpe).
    pub fn set_current_ramp(&mut self, steps: u32) {
        self.em.j_ext_ramp = steps;
    }

    /// Hace oscilar las corrientes externas como sin(ωt) (antena dipolar); ω = 0 las deja fijas.
    pub fn set_current_oscillation(&mut self, omega: f32) {
        if omega.is_finite() {
            self.em.j_ext_omega = omega as f64;
        }
    }

    /// Capa absorbente de anchura `width` en los bordes del toro: E y A se multiplican por
    /// (1 − f) en cada subpaso, con f creciendo cuadráticamente hasta `strength`.
    pub fn set_absorbing_layer(&mut self, width: u32, strength: f32) {
        if !strength.is_finite() {
            return;
        }
        let strength = (strength as f64).clamp(0.0, 1.0);
        if width == 0 || strength == 0.0 {
            self.em.absorb.iter_mut().for_each(|v| *v = 0.0);
            self.em.has_absorb = false;
            return;
        }
        if !self.ensure_em_full_buffers() {
            return;
        }
        let wd = width as f64;
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let mut d = f64::INFINITY;
            let dims = [self.w, self.h, self.d];
            for (a, c) in [x, y, z].into_iter().enumerate() {
                if a == 2 && self.dim == 2 {
                    continue;
                }
                let l = dims[a];
                if l <= 1 {
                    continue;
                }
                d = d.min(c as f64 + 0.5).min(l as f64 - c as f64 - 0.5);
            }
            self.em.absorb[i] = if d.is_finite() && d < wd { (strength * ((wd - d) / wd).powi(2)) as f32 } else { 0.0 };
        }
        self.em.has_absorb = true;
    }

    /// B_ab de la plaqueta (a, b) en una celda (a, b ∈ 0..dim).
    pub fn plaquette_field(&self, x: i32, y: i32, z: i32, a: u32, b: u32) -> f64 {
        let (a, b) = ((a as usize).min(self.dim - 1), (b as usize).min(self.dim - 1));
        if a == b {
            return 0.0;
        }
        self.plaquette_b(self.wrap_cell(x, y, z), a, b)
    }

    /// E_a en el enlace r → r + â.
    pub fn link_e(&self, x: i32, y: i32, z: i32, axis: u32) -> f64 {
        if self.em.e.len() < self.dim * self.n {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        self.em.e[a * self.n + self.wrap_cell(x, y, z)]
    }

    /// A_a en el enlace r → r + â.
    pub fn link_a(&self, x: i32, y: i32, z: i32, axis: u32) -> f64 {
        if self.em.a.len() < self.dim * self.n {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        self.em.a[a * self.n + self.wrap_cell(x, y, z)]
    }

    /// Fija A_a en un enlace (pulsos de fotones y montajes del laboratorio).
    pub fn set_link_a(&mut self, x: i32, y: i32, z: i32, axis: u32, value: f64) {
        if !value.is_finite() {
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let a = (axis as usize).min(self.dim - 1);
        let i = self.wrap_cell(x, y, z);
        self.em.a[a * self.n + i] = value.clamp(-1e6, 1e6);
        self.em.invalidate_phases();
    }

    /// Pulso gaussiano de A_axis(x) (σ = sigma, amplitud amp) centrado en x0, uniforme en y, z.
    pub fn add_photon_pulse(&mut self, x0: f32, sigma: f32, amp: f32, axis: u32) {
        if !(x0.is_finite() && sigma.is_finite() && amp.is_finite()) || sigma <= 0.0 {
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let a = (axis as usize).min(self.dim - 1);
        let amp = (amp as f64).clamp(-1e6, 1e6);
        let w = self.w as f64;
        for i in 0..self.n {
            let x = (i % self.w) as f64;
            let dx = crate::util::min_image(x - x0 as f64, w);
            self.em.a[a * self.n + i] += amp * (-(dx * dx) / (2.0 * (sigma as f64).powi(2))).exp();
        }
        self.em.invalidate_phases();
    }

    /// Copia el estado del campo U(1) de otro universo con la misma malla (modo, q, κ, s, A, E,
    /// cargas/corrientes externas, capa absorbente y fotón oscuro). Sirve para comparar dos evoluciones.
    pub fn copy_em_from(&mut self, other: &QuantumSpacetimeUniverse) {
        if (other.w, other.h, other.d) != (self.w, self.h, self.d)
            || self.sm.active
            || other.sm.active
            || self.higgs.mode == 3
            || other.higgs.mode == 3
            || (self.higgs.mode >= 1 && other.em.mode != 2)
            || (other.em.dp_active && (self.higgs.mode != 0 || self.ncol > 1))
        {
            return;
        }
        let links = self.dim * self.n;
        let n = self.n;
        let need_full = other.em.mode == 2
            || other.em.e.len() == links
            || other.em.has_ext
            || other.em.has_j_ext
            || other.em.has_absorb
            || other.em.dp_active;
        if need_full {
            if !self.ensure_em_full_buffers() {
                return;
            }
        } else if other.em.a.len() == links && !self.ensure_em_static_buffers() {
            return;
        }
        let (dp_a, dp_e, dp_force) = if other.em.dp_active {
            match (
                crate::util::try_clone_slice(&other.em.dp_a),
                crate::util::try_clone_slice(&other.em.dp_e),
                crate::util::try_alloc_vec(other.em.dp_force.len(), 0.0f64),
            ) {
                (Some(a), Some(e), Some(f)) => (a, e, f),
                _ => {
                    self.set_message("Memoria insuficiente para copiar el campo de fotón oscuro.");
                    return;
                }
            }
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        self.em.mode = other.em.mode;
        self.em.q = if self.higgs.mode == 2 { 0.5 * self.higgs.gp } else { other.em.q };
        self.em.kappa = other.em.kappa;
        self.em.substeps = other.em.substeps;
        self.em.eta = other.em.eta;
        self.em.damp_outside = other.em.damp_outside;
        self.em.book_capacity = other.em.book_capacity;
        self.em.has_ext = other.em.has_ext;
        self.em.has_j_ext = other.em.has_j_ext;
        self.em.j_ext_omega = other.em.j_ext_omega;
        self.em.j_ext_ramp = other.em.j_ext_ramp;
        self.em.has_absorb = other.em.has_absorb;
        self.em.uniform_e = other.em.uniform_e;
        self.em.compact = other.em.compact;
        self.em.dp_active = other.em.dp_active;
        self.em.dp_eps = other.em.dp_eps;
        self.em.dp_mass = other.em.dp_mass;
        self.em.dp_a = dp_a;
        self.em.dp_e = dp_e;
        self.em.dp_force = dp_force;
        if self.em.a.len() == links {
            if other.em.a.len() == links {
                self.em.a.copy_from_slice(&other.em.a);
            } else {
                self.em.a.fill(0.0);
            }
        }
        if self.em.e.len() == links {
            if other.em.e.len() == links {
                self.em.e.copy_from_slice(&other.em.e);
            } else {
                self.em.e.fill(0.0);
            }
        }
        if self.em.rho_ext.len() == n {
            if other.em.rho_ext.len() == n {
                self.em.rho_ext.copy_from_slice(&other.em.rho_ext);
            } else {
                self.em.rho_ext.fill(0.0);
            }
        }
        if self.em.j_ext.len() == links {
            if other.em.j_ext.len() == links {
                self.em.j_ext.copy_from_slice(&other.em.j_ext);
            } else {
                self.em.j_ext.fill(0.0);
            }
        }
        if self.em.absorb.len() == n {
            if other.em.absorb.len() == n {
                self.em.absorb.copy_from_slice(&other.em.absorb);
            } else {
                self.em.absorb.fill(0.0);
            }
        }
        self.em.invalidate_phases();
        if self.em.dp_active {
            self.enforce_dark_photon_cfl();
        }
        if self.higgs.mode >= 1 {
            self.higgs_enforce_cfl();
            self.higgs_store_gauss_ref();
        }
    }

    /// Marcadores de tubos de flujo y cargas externas: n × 3 floats [x, y, tipo].
    pub fn em_markers_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.em.markers)
    }

    pub fn em_markers_len(&self) -> u32 {
        (self.em.markers.len() / 3) as u32
    }

    /// Fase 14: activa o desactiva el campo de fotón oscuro U(1)_D con mezcla cinética `eps`
    /// (|ε| ≤ 0,99) y masa `mass` en la dinámica de Maxwell (modo EM 2), acotando por estabilidad
    /// CFL del leapfrog. Pone a cero A_D y E_D.
    pub fn set_dark_photon(&mut self, on: bool, eps: f32, mass: f32) {
        let eps_v = if eps.is_finite() { (eps as f64).clamp(-0.99, 0.99) } else { 0.0 };
        let mass_v = if mass.is_finite() { (mass as f64).max(0.0) } else { 0.0 };
        let links = self.dim * self.n;
        if on {
            if self.sm.active || self.higgs.mode != 0 || self.ncol > 1 {
                self.set_message(
                    "El fotón oscuro U(1)_D solo está disponible con electromagnetismo U(1) puro (sin SM, Higgs ni SU(N)).",
                );
                return;
            }
            let est = links.checked_mul(
                2 * std::mem::size_of::<u32>()
                    + 7 * std::mem::size_of::<f64>()
                    + 2 * std::mem::size_of::<f32>(),
            );
            if !self.check_mode_budget(est, "el fotón oscuro U(1)_D") {
                return;
            }
            if !self.ensure_em_full_buffers() {
                return;
            }
            let (Some(dp_a), Some(dp_e), Some(dp_force)) = (
                crate::util::try_alloc_vec(links, 0.0f64),
                crate::util::try_alloc_vec(links, 0.0f64),
                crate::util::try_alloc_vec(links, 0.0f64),
            ) else {
                self.set_message("Memoria insuficiente para asignar el campo de fotón oscuro.");
                return;
            };
            self.em.dp_active = true;
            self.em.dp_eps = eps_v;
            self.em.dp_mass = mass_v;
            self.em.dp_a = dp_a;
            self.em.dp_e = dp_e;
            self.em.dp_force = dp_force;
            self.enforce_dark_photon_cfl();
        } else {
            self.em.dp_active = false;
            self.em.dp_eps = eps_v;
            self.em.dp_mass = mass_v;
            self.em.dp_a = Vec::new();
            self.em.dp_e = Vec::new();
            self.em.dp_force = Vec::new();
            if self.em.mode == 0 && self.higgs.mode == 0 && !self.sm.active {
                self.release_em_buffers();
            }
        }
    }

    /// Energía exacta del sistema fotón visible + fotón oscuro U(1)_D:
    /// [E_total, E_vis_diag, E_dark_diag, E_dark_masa, E_mezcla].
    pub fn dark_photon_energy(&self) -> Vec<f64> {
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        if self.em.a.len() < links || self.em.e.len() < links {
            return vec![0.0; 5];
        }
        let kap = self.em.kappa;
        if !self.em.dp_active {
            let q = self.em.q;
            let compact = self.em.compact && q.abs() >= 1e-15;
            let q2 = q * q;
            let mut ev: f64 = self.em.e.iter().take(links).map(|&e| 0.5 * e * e).sum();
            for i in 0..n {
                for a in 0..dim {
                    for b in (a + 1)..dim {
                        let bb = self.plaquette_b(i, a, b);
                        ev += if compact { kap * (1.0 - (q * bb).cos()) / q2 } else { 0.5 * kap * bb * bb };
                    }
                }
            }
            return vec![ev, ev, 0.0, 0.0, 0.0];
        }
        if self.em.dp_a.len() < links || self.em.dp_e.len() < links {
            return vec![0.0; 5];
        }
        let eps = self.em.dp_eps;
        let inv = 1.0 / (1.0 - eps * eps);
        let m2 = self.em.dp_mass * self.em.dp_mass;
        let (mut ev_e, mut ed_e, mut emix_e, mut ed_m) = (0.0, 0.0, 0.0, 0.0);
        for l in 0..links {
            let e = self.em.e[l];
            let ed = self.em.dp_e[l];
            let ad = self.em.dp_a[l];
            ev_e += 0.5 * inv * e * e;
            ed_e += 0.5 * inv * ed * ed;
            emix_e -= inv * eps * e * ed;
            ed_m += 0.5 * m2 * ad * ad;
        }
        let (mut ev_b, mut ed_b, mut emix_b) = (0.0, 0.0, 0.0);
        let q = self.em.q;
        let compact = self.em.compact && q.abs() >= 1e-15;
        let q2 = q * q;
        for i in 0..n {
            for a in 0..dim {
                for b in (a + 1)..dim {
                    let bv = self.plaquette_b_from(&self.em.a, i, a, b);
                    let bd = self.plaquette_b_from(&self.em.dp_a, i, a, b);
                    ev_b += if compact { kap * (1.0 - (q * bv).cos()) / q2 } else { 0.5 * kap * bv * bv };
                    ed_b += 0.5 * kap * bd * bd;
                    emix_b += kap * eps * bv * bd;
                }
            }
        }
        let e_vis = ev_e + ev_b;
        let e_dark = ed_e + ed_b + ed_m;
        let e_mix = emix_e + emix_b;
        vec![e_vis + e_dark + e_mix, e_vis, e_dark, ed_m, e_mix]
    }
}

impl QuantumSpacetimeUniverse {
    /// Potencial vectorial oscuro A_D en el enlace r → r + â.
    pub fn dark_link_a(&self, x: i32, y: i32, z: i32, axis: u32) -> f64 {
        if !self.em.dp_active || self.em.dp_a.len() < self.dim * self.n {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        self.em.dp_a[a * self.n + self.wrap_cell(x, y, z)]
    }

    /// Campo eléctrico oscuro E_D en el enlace r → r + â.
    pub fn dark_link_e(&self, x: i32, y: i32, z: i32, axis: u32) -> f64 {
        if !self.em.dp_active || self.em.dp_e.len() < self.dim * self.n {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        self.em.dp_e[a * self.n + self.wrap_cell(x, y, z)]
    }
}
