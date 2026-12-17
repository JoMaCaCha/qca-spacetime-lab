//! Copia de campos electromagnéticos entre universos, marcadores y API del fotón oscuro U(1)_D.

use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

impl QuantumSpacetimeUniverse {
    /// Copia únicamente los escalares/parámetros de `self.em` (sin asignar búferes U(1), útil
    /// para SU(N) puro y Higgs adjunto modo 3, P1-7).
    pub(crate) fn copy_em_scalars(&mut self, other: &QuantumSpacetimeUniverse) {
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
        self.em.invalidate_phases();
    }

    pub(crate) fn copy_em_from_inner(&mut self, other: &QuantumSpacetimeUniverse) -> bool {
        let self_pure_sun = self.ncol > 1 && self.higgs.mode == 0;
        let other_pure_sun = other.ncol > 1 && other.higgs.mode == 0;
        if (other.w, other.h, other.d) != (self.w, self.h, self.d)
            || self.sm.active
            || other.sm.active
            || self.higgs.mode == 3
            || other.higgs.mode == 3
            || (self.higgs.mode >= 1 && other.em.mode != 2)
            || (other.em.dp_active && (self.higgs.mode != 0 || self.ncol > 1))
            || (self_pure_sun && (!other_pure_sun || self.ncol != other.ncol))
        {
            return false;
        }
        // En SU(N) puro sin Higgs los búferes U(1) (`em.a`/`em.e`) permanecen liberados (P1-7).
        if self_pure_sun {
            self.copy_em_scalars(other);
            return true;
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
                return false;
            }
        } else if other.em.a.len() == links && !self.ensure_em_static_buffers() {
            return false;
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
                    return false;
                }
            }
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        self.copy_em_scalars(other);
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
        true
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {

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
