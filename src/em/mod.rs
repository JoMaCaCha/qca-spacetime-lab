//! Modo electromagnetismo (§2.9 y §2.10): un campo gauge U(1) clásico en los enlaces, en la
//! formulación hamiltoniana de Wilson (Kogut–Susskind), acoplado a la caminata con fases de
//! Peierls. A_a(r) vive en el enlace r → r + â; B_ab(r) = A_a(r) + A_b(r+â) − A_a(r+b̂) − A_b(r).
//! Dinámica de Maxwell en gauge temporal con leapfrog y subpasos:
//!   E_a ← E_a − q·J_a (una vez); s veces: E_a ← E_a + (κ/s)·Σ_b [B_ab(r) − B_ab(r − b̂)], A ← A − E/s.
//! La ley de Gauss div E = q(ρ − ⟨ρ⟩) + (ρ_ext − ⟨ρ_ext⟩) se conserva exactamente (salvo el
//! redondeo de la materia en f32). Es electromagnetismo clásico real, no QED.

mod api;
mod maxwell;
mod transfer;

use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;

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
}
