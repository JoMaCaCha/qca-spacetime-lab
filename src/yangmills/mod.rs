//! Campos de Yang–Mills clásicos SU(2) y SU(3) con materia de color (§2.11) y quarks de Dirac
//! (§2.14). Teoría gauge en red de Kogut–Susskind, clásica:
//! - U_a(r) ∈ SU(N) transporta el color de r a r + â; Ẽ_a(r) ∈ ℝ^{N²−1} vive en el marco de r.
//! - Paso del campo: Ẽ_a ← Ẽ_a − q²·J_a (una vez); s veces: Ẽ^c_a ← Ẽ^c_a + (2κ/s)·Σ_b Im Tr(T^c·[P_ab + Q_ab]),
//!   U_a ← U_a·exp(−iẼ_a·T/s).
//! - Ley de Gauss: G(r) = Σ_a [Ẽ_a(r) − Ad(U_a(r−â))·Ẽ_a(r−â)] − q²·ρ(r), conservada exactamente.
//!
//! Es Yang–Mills clásico real: los gluones tienen color, interactúan entre sí y la dinámica es
//! caótica, pero **no confina** (el confinamiento es cuántico).

mod api;
mod diagnostics;
mod dynamics;
mod gauge;

use crate::sun::{quat_load, quat_reunitarize, quat_store, Algebra, Mat, Quat, C};
use rustfft::num_complex::Complex;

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
pub(super) fn cz() -> C {
    Complex::new(0.0, 0.0)
}
