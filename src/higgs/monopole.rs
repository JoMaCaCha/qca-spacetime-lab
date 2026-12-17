//! Higgs adjunto 3D, monopolos de 't Hooft–Polyakov, burbujas de vacío y proyecciones de flujo.

use super::{levi, nambu_monopole_pair_ansatz, HiggsField};
use crate::util::min_image;
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    // ------------------------------------------------------------------ monopolo de 't Hooft–Polyakov

    /// §2.12 (3D): SU(2) con un Higgs en la adjunta, acoplamiento g, v y λ. Pone φ = v·ẑ, π = 0,
    /// U = 1 y Ẽ = 0; la materia queda en pausa. Usa κ = c² y s del modo electromagnetismo.
    pub fn set_adjoint_higgs(&mut self, g: f32, v: f32, lambda: f32) {
        self.message.clear();
        if self.dim != 3 {
            self.set_message("El Higgs adjunto y el monopolo de 't Hooft–Polyakov son 3D.");
            return;
        }
        if self.scenario != 0 {
            self.set_message("El campo de Higgs se usa en el escenario materia (la materia queda en pausa).");
            return;
        }
        let total_bytes = self
            .estimate_colour_bytes_gauge_only(2)
            .and_then(|c| self.estimate_higgs_bytes(3).and_then(|h| c.checked_add(h)));
        if !self.check_mode_budget(total_bytes, "Higgs adjunto SU(2)") {
            return;
        }
        if self.ncol != 2 {
            if !self.resize_colour_gauge_only(2) {
                return;
            }
        } else {
            self.ym = crate::yangmills::YmField::new(1, self.dim, 0);
            let Some(ym) = crate::yangmills::YmField::try_new(2, self.dim, self.n) else {
                self.higgs = HiggsField::new();
                self.em.mode = 0;
                self.ncol = 1;
                self.sync_engine();
                self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                return;
            };
            self.ym = ym;
        }
        if !self.higgs_alloc(3) {
            self.higgs = HiggsField::new();
            if self.ncol > 1 {
                self.ncol = 1;
                self.ym = crate::yangmills::YmField::new(1, self.dim, 0);
            }
            self.sync_engine();
            return;
        }
        self.e_cap = 0.0;
        self.higgs.g = crate::util::clamp_finite(g as f64, -10.0, 10.0, 0.5);
        self.higgs.v = crate::util::clamp_finite(v as f64, 0.0, 10.0, 1.0);
        self.higgs.lambda = crate::util::clamp_finite(lambda as f64, 0.0, 10.0, 0.0);
        self.higgs.mode = 3;
        for i in 0..self.n {
            self.higgs.phi[3 * i + 2] = self.higgs.v;
        }
        self.higgs_enforce_cfl();
        self.bos.record = false;
        self.sync_engine();
        self.clear();
        // El Higgs adjunto SU(2) (modo 3) no acopla a U(1): solo requiere tablas de vecinos `nbp`/`nbm`.
        self.release_em_buffers();
        if !self.ensure_nb_tables() {
            self.higgs = HiggsField::new();
            self.em.mode = 0;
            if self.ncol > 1 {
                self.ncol = 1;
                self.ym = crate::yangmills::YmField::new(1, self.dim, 0);
            }
            self.sync_engine();
            return;
        }
        self.em.mode = 2;
        self.higgs_store_gauss_ref();
    }

    /// Erizo de 't Hooft–Polyakov centrado en (x, y, z): φ = v·h(r)·r̂ y A_i^a = ε_aij·r̂_j·(1 − K)/(g·r),
    /// con U = exp(+i·g·A·T) a lo largo de cada enlace. Con λ = 0, h y K son la solución exacta de
    /// Prasad–Sommerfield (ξ = g·v·r); con λ > 0, perfiles de prueba que la relajación corrige. Una
    /// capa de 2 celdas en el borde de la caja queda congelada en esos campos.
    pub fn seed_thooft_polyakov(&mut self, x: f32, y: f32, z: f32) {
        if self.higgs.mode != 3 {
            self.set_message("Primero activa el Higgs adjunto (set_adjoint_higgs).");
            return;
        }
        if !(x.is_finite() && y.is_finite() && z.is_finite()) {
            return;
        }
        self.clear_higgs_pins();
        self.higgs.frozen_link.fill(0);
        self.higgs.has_frozen = false;
        let (c0, n) = ([x as f64, y as f64, z as f64], self.n);
        let (ga, v) = (self.higgs.g.abs(), self.higgs.v);
        let bps = self.higgs.lambda == 0.0;
        let mh = (2.0 * self.higgs.lambda).sqrt() * v;
        let c = self.higgs_c2().sqrt();
        let profiles = |r: f64| -> (f64, f64) {
            let xi = ga * v * r;
            if bps {
                if xi < 1e-6 {
                    return (xi / 3.0, 1.0);
                }
                (1.0 / xi.tanh() - 1.0 / xi, xi / xi.sinh())
            } else {
                let h = (r * mh.max(ga * v) / (2.0 * c.max(1e-9))).tanh();
                let k = if xi < 1e-6 { 1.0 } else { xi / xi.sinh() };
                (h, k)
            }
        };
        // Higgs
        for i in 0..n {
            let (px, py, pz) = self.coords(i);
            let d = [px as f64 - c0[0], py as f64 - c0[1], pz as f64 - c0[2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let (h, _) = profiles(r);
            for (k, &dk) in d.iter().enumerate() {
                self.higgs.phi[3 * i + k] = if r > 1e-9 { v * h * dk / r } else { 0.0 };
                self.higgs.pi[3 * i + k] = 0.0;
            }
        }
        // enlaces: A en el punto medio del enlace
        for a in 0..3 {
            for i in 0..n {
                let (px, py, pz) = self.coords(i);
                let mut d = [px as f64 - c0[0], py as f64 - c0[1], pz as f64 - c0[2]];
                d[a] += 0.5;
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let mut th = [0.0f64; 3];
                if r > 1e-9 {
                    let (_, k) = profiles(r);
                    let rh = [d[0] / r, d[1] / r, d[2] / r];
                    // A_a^c = ε_{c a j}·r̂_j·(1 − K)/(g·r); θ^c = −g·A_a^c (U = exp(+igA·T) = exp(−iθ·T))
                    for (cc, th_c) in th.iter_mut().enumerate() {
                        let mut s = 0.0;
                        for (j, &rh_j) in rh.iter().enumerate() {
                            s += levi(cc, a, j) * rh_j;
                        }
                        *th_c = -s * (1.0 - k) / r;
                    }
                }
                let u = self.ym.alg.exp_minus_i(&th);
                self.ym.set_link(a * n + i, &u);
                self.ym.e[(a * n + i) * 3] = 0.0;
                self.ym.e[(a * n + i) * 3 + 1] = 0.0;
                self.ym.e[(a * n + i) * 3 + 2] = 0.0;
            }
        }
        // capa congelada de 2 celdas en el borde de la caja
        let dims = [self.w, self.h, self.d];
        for i in 0..n {
            let (px, py, pz) = self.coords(i);
            let p = [px, py, pz];
            let edge = (0..3).any(|k| p[k] < 2 || p[k] + 2 >= dims[k]);
            if edge {
                self.higgs.pinned[i] = 1;
                for k in 0..3 {
                    self.higgs.pin_val[3 * i + k] = self.higgs.phi[3 * i + k];
                }
                for a in 0..3 {
                    self.higgs.frozen_link[a * n + i] = 1;
                }
                self.higgs.has_pins = true;
                self.higgs.has_frozen = true;
            }
        }
        self.higgs_store_gauss_ref();
    }
}


#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Par monopolo-antimonopolo (ansatz de Nambu) a lo largo de z, centrado en (x, y, z) y
    /// separado d: φ̂ gira de un polo al otro (Θ = θ₁ − θ₂), |φ| = v·h(r₁)·h(r₂) y
    /// A_i^a = ε_abc·φ̂_b·∂_iφ̂_c/g (D φ̂ = 0 lejos de los núcleos). Los núcleos (r < 1,5) quedan
    /// fijados hasta `clear_higgs_pins`.
    pub fn seed_monopole_pair(&mut self, x: f32, y: f32, z: f32, d: f32) {
        if self.higgs.mode != 3 {
            self.set_message("Primero activa el Higgs adjunto (set_adjoint_higgs).");
            return;
        }
        if !(x.is_finite() && y.is_finite() && z.is_finite() && d.is_finite()) {
            return;
        }
        let n = self.n;
        let (g, v) = (self.higgs.g, self.higgs.v);
        let p1 = [x as f64, y as f64, z as f64 + 0.5 * d as f64];
        let p2 = [x as f64, y as f64, z as f64 - 0.5 * d as f64];
        let mw = self.higgs_c2().sqrt() * g * v;
        let sig2 = 2.0 * (0.5 * d as f64).powi(2).max(1.0);
        let hat = |p: [f64; 3]| nambu_monopole_pair_ansatz(p, p1, p2, sig2, mw);
        for i in 0..n {
            let (px, py, pz) = self.coords(i);
            let (dir, h) = hat([px as f64, py as f64, pz as f64]);
            for (k, &dk) in dir.iter().enumerate() {
                self.higgs.phi[3 * i + k] = v * h * dk;
                self.higgs.pi[3 * i + k] = 0.0;
            }
        }
        for a in 0..3 {
            for i in 0..n {
                let (px, py, pz) = self.coords(i);
                let p = [px as f64, py as f64, pz as f64];
                let q0 = p;
                let mut q1 = p;
                q1[a] += 1.0;
                let mut mid = p;
                mid[a] += 0.5;
                let (n0, _) = hat(q0);
                let (n1, _) = hat(q1);
                let (nm, _) = hat(mid);
                // Con D = ∂ − ig[A, ·], D φ̂ = 0 pide A_a^c = −ε_cbe·φ̂_b·∂_aφ̂_e/g (el mismo signo que
                // el erizo, A_i^a = ε_aij·r̂_j/(g·r)); ∂_aφ̂ ≈ φ̂(r+â) − φ̂(r) y θ^c = −g·A_a^c
                let dphi = [n1[0] - n0[0], n1[1] - n0[1], n1[2] - n0[2]];
                let mut th = [0.0f64; 3];
                for (cc, th_c) in th.iter_mut().enumerate() {
                    let mut s = 0.0;
                    for (b, &nmb) in nm.iter().enumerate() {
                        for (e, &dpe) in dphi.iter().enumerate() {
                            s += levi(cc, b, e) * nmb * dpe;
                        }
                    }
                    *th_c = s;
                }
                let u = self.ym.alg.exp_minus_i(&th);
                self.ym.set_link(a * n + i, &u);
                for c in 0..3 {
                    self.ym.e[(a * n + i) * 3 + c] = 0.0;
                }
            }
        }
        self.clear_higgs_pins();
        self.higgs.frozen_link.fill(0);
        self.higgs.has_frozen = false;
        self.pin_higgs_cells(p1[0] as f32, p1[1] as f32, p1[2] as f32, 1.5);
        self.pin_higgs_cells(p2[0] as f32, p2[1] as f32, p2[2] as f32, 1.5);
        self.higgs_store_gauss_ref();
    }

    /// Flujo de φ̂·B por la superficie de un cubo de semilado `half` centrado en (x, y, z), en
    /// unidades de 4π/g (proyección abeliana de 't Hooft: el ángulo de cada plaqueta alrededor de
    /// φ̂ en su esquina). En el Higgs abeliano, el flujo de B (con cuerdas) en unidades de 2π/q.
    pub fn monopole_flux(&self, x: f32, y: f32, z: f32, half: u32) -> f64 {
        if self.dim != 3 || half == 0 || !(x.is_finite() && y.is_finite() && z.is_finite()) {
            return 0.0;
        }
        let max_h = (self.w.min(self.h).min(self.d) / 2).saturating_sub(1);
        if max_h == 0 {
            return 0.0;
        }
        let h = (half as usize).min(max_h).min(128) as i32;
        let cx = (x as f64).rem_euclid(self.w as f64).round() as i32;
        let cy = (y as f64).rem_euclid(self.h as f64).round() as i32;
        let cz = (z as f64).rem_euclid(self.d as f64).round() as i32;
        let (x0, y0, z0) = (cx - h, cy - h, cz - h);
        let (x1, y1, z1) = (cx + h, cy + h, cz + h);
        let is_adj = self.higgs.mode == 3;
        let mut total = 0.0;
        // caras normales a cada eje: plano (a, b) con la normal c = a × b
        let faces: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];
        for (axis, &(a, b)) in faces.iter().enumerate() {
            for side in 0..2 {
                let fixed = if side == 0 { [x0, y0, z0][axis] } else { [x1, y1, z1][axis] };
                let sign = if side == 0 { -1.0 } else { 1.0 };
                let lo = [x0, y0, z0];
                let hi = [x1, y1, z1];
                for s in lo[a]..hi[a] {
                    for t in lo[b]..hi[b] {
                        let mut p = [0i32; 3];
                        p[axis] = fixed;
                        p[a] = s;
                        p[b] = t;
                        let i = self.wrap_cell(p[0], p[1], p[2]);
                        // En modo adjunto (mode == 3) `plaquette_angle` devuelve el ángulo proyectado en φ̂;
                        // en modo abeliano/doblete sumamos `higgs_bt` sin multiplicar dos veces por q
                        // (igual que `higgs_plane_flux`).
                        let val = if is_adj {
                            self.plaquette_angle(i, a, b)
                        } else {
                            self.higgs_bt(i, a, b)
                        };
                        total += sign * val;
                    }
                }
            }
        }
        if is_adj {
            total / (4.0 * PI)
        } else {
            let q = if self.higgs_q() != 0.0 { self.higgs_q() } else { 1.0 };
            total * q / (2.0 * PI)
        }
    }

    /// Celda de |φ| mínimo a menos de `radius` de (x, y, z): [x, y, z, |φ|] (sigue los polos).
    pub fn higgs_min_abs_near(&self, x: f32, y: f32, z: f32, radius: f32) -> Vec<f64> {
        if self.higgs.mode == 0 {
            return vec![0.0; 4];
        }
        if !(x.is_finite() && y.is_finite() && z.is_finite() && radius.is_finite()) || radius < 0.0 {
            return vec![0.0, 0.0, 0.0, f64::NAN];
        }
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let r2 = (radius as f64).powi(2);
        let nf = self.higgs.nf.max(1);
        let mut best = (f64::INFINITY, 0usize);
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 - x as f64, dims[0]);
            let dy = min_image(py as f64 - y as f64, dims[1]);
            let dz = if self.dim == 3 { min_image(pz as f64 - z as f64, dims[2]) } else { 0.0 };
            if dx * dx + dy * dy + dz * dz > r2 {
                continue;
            }
            let a: f64 = self.higgs.phi[i * nf..(i + 1) * nf].iter().map(|v| v * v).sum();
            if a < best.0 {
                best = (a, i);
            }
        }
        if !best.0.is_finite() {
            return vec![0.0, 0.0, 0.0, f64::NAN];
        }
        let (px, py, pz) = self.coords(best.1);
        vec![px as f64, py as f64, pz as f64, best.0.sqrt()]
    }

    /// B de la plaqueta (a, b) con esquina en (x, y, z) incluidas las cuerdas de Dirac (abeliano).
    /// Con la energía compacta, q·B se toma en (−π, π] (el flujo físico).
    pub fn higgs_plaquette_b(&self, x: i32, y: i32, z: i32, a: u32, b: u32) -> f64 {
        let i = self.wrap_cell(x, y, z);
        let (a, b) = ((a as usize).min(self.dim - 1), (b as usize).min(self.dim - 1));
        if a == b {
            return 0.0;
        }
        let bb = self.higgs_bt(i, a, b);
        let q = self.higgs_q();
        if self.em.compact && q != 0.0 {
            crate::util::wrap_angle(q * bb) / q
        } else {
            bb
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// Razón Σ½c²|DΦ|² / Σ(1/g²)·2κ(2 − Re Tr P) en la corteza r0 < r < r1 alrededor de (x, y, z)
    /// (Bogomolny: 1).
    pub fn higgs_bogomolny_ratio(&self, x: f32, y: f32, z: f32, r0: f32, r1: f32) -> f64 {
        if self.higgs.mode != 3 || !(x.is_finite() && y.is_finite() && z.is_finite() && r0.is_finite() && r1.is_finite()) {
            return 0.0;
        }
        let n = self.n;
        let c2 = self.higgs_c2();
        let kap = self.em.kappa;
        let g2 = self.higgs.g * self.higgs.g;
        if g2 <= 1e-30 {
            return 0.0;
        }
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let (mut gr, mut mg) = (0.0, 0.0);
        for i in 0..n {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 + 0.5 - x as f64, dims[0]);
            let dy = min_image(py as f64 + 0.5 - y as f64, dims[1]);
            let dz = min_image(pz as f64 + 0.5 - z as f64, dims[2]);
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r < r0 as f64 || r >= r1 as f64 {
                continue;
            }
            for a in 0..3 {
                gr += 0.5 * c2 * self.higgs_grad2(i, a);
                for b in (a + 1)..3 {
                    mg += 2.0 * kap * (2.0 - self.ym_plaq_p(i, a, b).trace().re) / g2;
                }
            }
        }
        if mg > 0.0 {
            gr / mg
        } else {
            0.0
        }
    }

    /// Puntero a φ (f64, nf por celda) y a π.
    pub fn higgs_phi_ptr(&self) -> *const f64 {
        crate::util::slice_ptr_or_null(&self.higgs.phi)
    }

    pub fn higgs_phi_len(&self) -> u32 {
        self.higgs.phi.len() as u32
    }

    pub fn higgs_pi_ptr(&self) -> *const f64 {
        crate::util::slice_ptr_or_null(&self.higgs.pi)
    }

    pub fn higgs_pi_len(&self) -> u32 {
        self.higgs.pi.len() as u32
    }

    pub fn higgs_components(&self) -> u32 {
        self.higgs.nf as u32
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Sesgo lineal −ε·Re φ en el potencial del Higgs abeliano (falso vacío en −v, verdadero en +v;
    /// pensado para campo escalar real con q = 0: con q ≠ 0 rompe la simetría gauge U(1)).
    pub fn set_higgs_bias(&mut self, eps: f32) {
        self.higgs.bias = crate::util::clamp_finite(eps as f64, -1e3, 1e3, 0.0);
    }

    /// Siembra una burbuja esférica de vacío verdadero (Re φ > 0) de radio `radius` y grosor de
    /// pared `wall` rodeada de falso vacío (Re φ < 0) en el Higgs abeliano (Im φ = 0, π = 0).
    /// La expansión o colapso posterior es dinámica clásica de campo; la nucleación por túnel
    /// corresponde al módulo cuántico `false_vacuum_lockdown`.
    pub fn seed_vacuum_bubble(&mut self, cx_pos: f32, cy_pos: f32, cz_pos: f32, radius: f32, wall: f32) {
        if self.higgs.mode != 1
            || !(cx_pos.is_finite() && cy_pos.is_finite() && cz_pos.is_finite() && radius.is_finite() && wall.is_finite())
        {
            return;
        }
        let v = self.higgs.v;
        let lam = self.higgs.lambda;
        let eps = self.higgs.bias;
        if v <= 0.0 || lam <= 0.0 {
            self.set_message("La burbuja de vacío requiere v > 0 y λ > 0.");
            return;
        }
        let spinodal = (8.0 / (3.0 * 3.0_f64.sqrt())) * lam * v.powi(3);
        if eps.abs() >= 0.999 * spinodal {
            self.set_message("El sesgo ε supera el límite espinodal: no existe falso vacío metaestable.");
            return;
        }
        let newton = |mut x: f64| -> f64 {
            for _ in 0..20 {
                let f = 4.0 * lam * x * (x * x - v * v) - eps;
                let fp = 4.0 * lam * (3.0 * x * x - v * v);
                if fp.abs() < 1e-12 {
                    break;
                }
                x -= f / fp;
            }
            x
        };
        let sign = if eps >= 0.0 { 1.0 } else { -1.0 };
        let phi_t = newton(sign * v);
        let phi_f = newton(-sign * v);
        let mid = 0.5 * (phi_t + phi_f);
        let half = 0.5 * (phi_t - phi_f);
        let rr = (radius as f64).max(0.5);
        let ww = (wall as f64).max(0.5);
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 - cx_pos as f64, dims[0]);
            let dy = min_image(py as f64 - cy_pos as f64, dims[1]);
            let dz = if self.dim == 3 { min_image(pz as f64 - cz_pos as f64, dims[2]) } else { 0.0 };
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            self.higgs.phi[2 * i] = mid - half * ((r - rr) / ww).tanh();
            self.higgs.phi[2 * i + 1] = 0.0;
            self.higgs.pi[2 * i] = 0.0;
            self.higgs.pi[2 * i + 1] = 0.0;
        }
        self.higgs_store_gauss_ref();
    }

    /// Fracción de celdas en el vacío verdadero (Re φ > 0 si ε ≥ 0, o Re φ < 0 si ε < 0) en el Higgs abeliano.
    pub fn higgs_true_vacuum_fraction(&self) -> f64 {
        if self.higgs.mode != 1 || self.n == 0 {
            return 0.0;
        }
        let cnt = if self.higgs.bias < 0.0 {
            (0..self.n).filter(|&i| self.higgs.phi[2 * i] < 0.0).count()
        } else {
            (0..self.n).filter(|&i| self.higgs.phi[2 * i] > 0.0).count()
        };
        cnt as f64 / self.n as f64
    }
}

impl QuantumSpacetimeUniverse {
    /// Ángulo de la plaqueta xy para el dibujo (q·B módulo 2π con la energía compacta).
    pub(crate) fn higgs_plaquette_angle_xy(&self, i: usize) -> f64 {
        let a = self.plaquette_angle(i, 0, 1);
        if self.higgs.mode != 3 && self.em.compact {
            crate::util::wrap_angle(a)
        } else {
            a
        }
    }

    /// Ángulo de la plaqueta (a, b) en r: abeliano q·B_total; adjunto 2·atan2(p·φ̂, p₀) con
    /// P = p₀ + i·p·σ en el marco de r.
    fn plaquette_angle(&self, i: usize, a: usize, b: usize) -> f64 {
        if self.higgs.mode == 3 {
            let p = self.ym_plaq_p(i, a, b);
            // P = p₀ + i·(p₁σ₁ + p₂σ₂ + p₃σ₃): P₀₀ = p₀ + i·p₃, P₀₁ = p₂ + i·p₁
            let (p0, p1, p2, p3) = (p.a[0].re, p.a[1].im, p.a[1].re, p.a[0].im);
            let f = &self.higgs.phi[3 * i..3 * i + 3];
            let nrm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-12);
            let proj = (p1 * f[0] + p2 * f[1] + p3 * f[2]) / nrm;
            2.0 * proj.atan2(p0)
        } else {
            self.higgs_q() * self.higgs_bt(i, a, b)
        }
    }
}
