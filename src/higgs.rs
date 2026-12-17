//! Mecanismo de Higgs clásico (§2.12): un campo escalar aparte, acoplado a los enlaces de §2.9
//! (U(1)) y de §2.11 (SU(2)). La materia de la caminata queda en pausa mientras está activo.
//! - Abeliano: φ ∈ ℂ con carga q, D_aφ = e^{−iqA_a(r)}·φ(r+â) − φ(r).
//! - Doblete SU(2)×U(1)_Y: Φ ∈ ℂ², D_aΦ = e^{−i(g′/2)A_a(r)}·U_a(r)†·Φ(r+â) − Φ(r).
//! - Adjunto (3D, monopolo de 't Hooft–Polyakov): Φ = φ^c·T^c, D_aΦ = U_a(r)†·Φ(r+â)·U_a(r) − Φ(r).
//!
//! Leapfrog con Δt = 1/s: π ← π + Δt·F_φ; E ← E + Δt·(F_gauge − q·J); φ ← φ + Δt·π; A ← A − Δt·E
//! (U ← U·exp(−iΔt·Ẽ·T)). Las leyes de Gauss (div E + 2q·Im(φ*π) y sus versiones no abelianas)
//! se conservan exactamente. Es el Higgs clásico real, puesto a mano, como en el modelo estándar.

use crate::sun::{quat_conj, quat_exp_minus_i, quat_load, quat_mul, quat_store, C};
use crate::util::{max_propagating_nan, min_image};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

pub struct HiggsField {
    /// 0 = desactivado, 1 = abeliano, 2 = doblete electrodébil, 3 = adjunto.
    pub mode: u32,
    pub v: f64,
    pub lambda: f64,
    /// Sesgo lineal explícito −ε·Re φ en el potencial abeliano (falso vacío; solo con q = 0).
    pub bias: f64,
    /// Doblete: acoplamiento SU(2); adjunto: g.
    pub g: f64,
    /// Doblete: acoplamiento U(1)_Y (la carga del Higgs es g′/2).
    pub gp: f64,
    /// f64 por celda en φ y π: 2 (abeliano), 4 (doblete), 3 (adjunto, real).
    pub nf: usize,
    pub phi: Vec<f64>,
    pub pi: Vec<f64>,
    /// Ley de Gauss de referencia (abeliano: n; doblete: 3n de SU(2) y n de U(1); adjunto: 3n).
    pub g_ref: Vec<f64>,
    pub pinned: Vec<u8>,
    pub pin_val: Vec<f64>,
    pub has_pins: bool,
    /// Enlaces congelados (capa de borde del monopolo): ni U ni Ẽ cambian.
    pub frozen_link: Vec<u8>,
    pub has_frozen: bool,
    /// Flujo fijo de cuerdas de Dirac por plaqueta (planos xy, xz, yz): monopolos externos.
    pub string_b: Vec<f64>,
    pub has_string: bool,
    /// cos y sin de q·A por enlace (trabajo de cada subpaso).
    pub ph: Vec<f64>,
    /// Búfer reutilizable de plaquetas U(1) precalculadas por subpaso.
    pub plaq_buf: Vec<f64>,
    /// Búfer reutilizable de campos transportados (doblete W o adjunto X) por enlace.
    pub work_buf: Vec<f64>,
    pub vortices: Vec<f32>,
    pub energy_density: Vec<f32>,
}

impl HiggsField {
    pub fn new() -> Self {
        HiggsField {
            mode: 0,
            v: 1.0,
            lambda: 0.00125,
            bias: 0.0,
            g: 0.3,
            gp: 0.18,
            nf: 2,
            phi: Vec::new(),
            pi: Vec::new(),
            g_ref: Vec::new(),
            pinned: Vec::new(),
            pin_val: Vec::new(),
            has_pins: false,
            frozen_link: Vec::new(),
            has_frozen: false,
            string_b: Vec::new(),
            has_string: false,
            ph: Vec::new(),
            plaq_buf: Vec::new(),
            work_buf: Vec::new(),
            vortices: Vec::with_capacity(3 * 256),
            energy_density: Vec::new(),
        }
    }
}

/// Índice del plano (a, b) con a < b: xy = 0, xz = 1, yz = 2.
#[inline(always)]
fn plane(a: usize, b: usize) -> usize {
    a + b - 1
}

use crate::util::cx;

impl QuantumSpacetimeUniverse {
    /// Enforza la condición CFL de leapfrog para todos los modos activos del sector de Higgs
    /// (bosones gauge masivos y modo escalar radial) tras cambiar subpasos, κ, q, g, g′, v o λ.
    pub(crate) fn higgs_enforce_cfl(&mut self) {
        if self.higgs.mode == 0 {
            return;
        }
        let s2 = (self.em.substeps.max(1) as f64).powi(2);
        let dim_f = self.dim as f64;
        let v2 = self.higgs.v * self.higgs.v;
        // Modos gauge masivos: 4·κ·(dim + mass_coeff) ≤ 4·0.95·s²  ⇒  κ ≤ 0.95·s² / (dim + mass_coeff)
        let mass_coeff = match self.higgs.mode {
            1 => 0.5 * self.em.q * self.em.q * v2,
            2 => 0.125 * (self.higgs.g * self.higgs.g + self.higgs.gp * self.higgs.gp) * v2,
            3 => 0.25 * self.higgs.g * self.higgs.g * v2,
            _ => 0.0,
        };
        let kappa_max = (0.95 * s2) / (dim_f + mass_coeff).max(1e-12);
        if self.em.kappa > kappa_max {
            self.em.kappa = kappa_max;
        }
        // Modo escalar radial: 4·dim·c² + 4·λ·v² ≤ 4·s²  ⇒  λ·v² ≤ 0.85·(s² − dim·c²)
        let max_lam_v2 = (0.85 * (s2 - dim_f * self.higgs_c2())).max(0.0);
        let lam_max = if v2 > 0.0 {
            (max_lam_v2 / v2).min(10.0)
        } else {
            10.0
        };
        if self.higgs.lambda > lam_max {
            self.higgs.lambda = lam_max;
        }
    }

    /// c² = κ: el escalar y el fotón comparten la velocidad c = √κ (§2.12).
    #[inline(always)]
    fn higgs_c2(&self) -> f64 {
        self.em.kappa
    }

    /// Carga U(1) que ve el Higgs: q (abeliano) o g′/2 (doblete).
    #[inline(always)]
    fn higgs_q(&self) -> f64 {
        self.em.q
    }

    /// B total de la plaqueta (a, b) en r: B[A] más el flujo de las cuerdas de Dirac.
    #[inline(always)]
    pub(crate) fn higgs_bt(&self, i: usize, a: usize, b: usize) -> f64 {
        let mut bb = self.plaquette_b(i, a, b);
        if self.higgs.has_string {
            let (lo, hi, sg) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
            bb += sg * self.higgs.string_b[plane(lo, hi) * self.n + i];
        }
        bb
    }

    /// Precalcula las plaquetas U(1) (compactas o lineales, incluidas las cuerdas de Dirac) en una
    /// sola pasada: 1 plano en 2D (xy) o 3 planos en 3D (0 = xy, 1 = xz, 2 = yz).
    fn higgs_fill_plaq(&self, plaq: &mut [f64]) {
        let n = self.n;
        let q = self.higgs_q();
        let compact = self.em.compact && q.abs() > 1e-15;
        let val = |bb: f64| if compact { (q * bb).sin() / q } else { bb };
        if self.dim == 2 {
            for (i, dst) in plaq.iter_mut().enumerate().take(n) {
                *dst = val(self.higgs_bt(i, 0, 1));
            }
        } else {
            for i in 0..n {
                plaq[i] = val(self.higgs_bt(i, 0, 1));
                plaq[n + i] = val(self.higgs_bt(i, 0, 2));
                plaq[2 * n + i] = val(self.higgs_bt(i, 1, 2));
            }
        }
    }

    /// Fuerza magnética κ·Σ_b [B(r) − B(r − b̂)] sobre E_a(r) a partir de las plaquetas precalculadas.
    #[inline(always)]
    fn higgs_curl_from_plaq(&self, plaq: &[f64], i: usize, a: usize) -> f64 {
        let n = self.n;
        let f = if self.dim == 2 {
            if a == 0 {
                plaq[i] - plaq[self.nb(i, 1, -1)]
            } else {
                plaq[self.nb(i, 0, -1)] - plaq[i]
            }
        } else {
            match a {
                0 => (plaq[i] - plaq[self.nb(i, 1, -1)]) + (plaq[n + i] - plaq[n + self.nb(i, 2, -1)]),
                1 => (plaq[self.nb(i, 0, -1)] - plaq[i]) + (plaq[2 * n + i] - plaq[2 * n + self.nb(i, 2, -1)]),
                _ => (plaq[n + self.nb(i, 0, -1)] - plaq[n + i]) + (plaq[2 * n + self.nb(i, 1, -1)] - plaq[2 * n + i]),
            }
        };
        self.em.kappa * f
    }

    fn higgs_refresh_phases(&mut self) -> bool {
        let q = self.higgs_q();
        let links = self.dim * self.n;
        if self.em.a.len() < links {
            return false;
        }
        if !crate::util::try_resize_vec(&mut self.higgs.ph, 2 * links, 0.0) {
            self.set_message("Memoria insuficiente al reservar las fases del campo de Higgs.");
            return false;
        }
        for l in 0..links {
            let (s, c) = (q * self.em.a[l]).sin_cos();
            self.higgs.ph[2 * l] = c;
            self.higgs.ph[2 * l + 1] = s;
        }
        true
    }

    /// Estima la huella en bytes de los búferes del campo de Higgs para `nf` componentes
    /// (incluyendo campos `em` U(1), tablas de vecinos y búferes auxiliares `plaq_buf`/`work_buf`).
    pub(crate) fn estimate_higgs_bytes(&self, nf: usize) -> Option<usize> {
        let g_mult = if nf == 4 { 4 } else if nf == 3 { 3 } else { 1 };
        let n_planes = if self.dim == 2 { 1 } else { 3 };
        let links = self.dim.checked_mul(self.n)?;
        let work_elems = if nf >= 3 { nf.checked_mul(links)? } else { 0 };
        // phi, pi, pin_val (3*nf*n) + string_b (3*n) + g_ref (g_mult*n) + plaq_buf (n_planes*n)
        // + work_buf (nf*links en modos 2/3) + ph (2*links) + em (a, e, j, j_ext = 4*links, rho_ext = n)
        let f64_elems = self
            .n
            .checked_mul(3 * nf + 4 + g_mult + n_planes)?
            .checked_add(work_elems)?
            .checked_add(links.checked_mul(6)?)?;
        // higgs.energy_density (n) + em.ph (2*links) + em.absorb/energy_density (2*n)
        let f32_elems = self.n.checked_mul(3)?.checked_add(links.checked_mul(2)?)?;
        // em.nbp + em.nbm (2*links)
        let u32_elems = links.checked_mul(2)?;
        let u8_elems = self.n.checked_add(links)?;
        f64_elems
            .checked_mul(std::mem::size_of::<f64>())?
            .checked_add(f32_elems.checked_mul(std::mem::size_of::<f32>())?)?
            .checked_add(u32_elems.checked_mul(std::mem::size_of::<u32>())?)?
            .checked_add(u8_elems)
    }

    /// Reserva φ y π (y los auxiliares) de forma falible para el modo dado.
    pub(crate) fn higgs_alloc(&mut self, nf: usize) -> bool {
        let n = self.n;
        let Some(links) = self.dim.checked_mul(n) else {
            return false;
        };
        let Some(nf_n) = nf.checked_mul(n) else {
            return false;
        };
        let g_len = if nf == 4 {
            4usize.checked_mul(n)
        } else if nf == 3 {
            3usize.checked_mul(n)
        } else {
            Some(n)
        };
        let (Some(g_len), Some(str_len)) = (g_len, 3usize.checked_mul(n)) else {
            return false;
        };
        let (Some(phi), Some(pi), Some(pinned), Some(pin_val), Some(frozen_link), Some(string_b), Some(energy_density), Some(g_ref)) = (
            crate::util::try_alloc_vec(nf_n, 0.0f64),
            crate::util::try_alloc_vec(nf_n, 0.0f64),
            crate::util::try_alloc_vec(n, 0u8),
            crate::util::try_alloc_vec(nf_n, 0.0f64),
            crate::util::try_alloc_vec(links, 0u8),
            crate::util::try_alloc_vec(str_len, 0.0f64),
            crate::util::try_alloc_vec(n, 0.0f32),
            crate::util::try_alloc_vec(g_len, 0.0f64),
        ) else {
            self.set_message("Memoria insuficiente al asignar los búferes del campo de Higgs.");
            return false;
        };
        self.higgs.nf = nf;
        self.higgs.phi = phi;
        self.higgs.pi = pi;
        self.higgs.pinned = pinned;
        self.higgs.pin_val = pin_val;
        self.higgs.has_pins = false;
        self.higgs.frozen_link = frozen_link;
        self.higgs.has_frozen = false;
        self.higgs.string_b = string_b;
        self.higgs.has_string = false;
        self.higgs.plaq_buf.clear();
        self.higgs.work_buf.clear();
        self.higgs.energy_density = energy_density;
        self.higgs.g_ref = g_ref;
        true
    }

    // ------------------------------------------------------------------ paso

    /// Un paso del Higgs con s subpasos (la materia queda en pausa).
    pub(crate) fn higgs_step(&mut self) {
        let s = self.em.substeps.max(1);
        let dt = 1.0 / s as f64;
        for _ in 0..s {
            if self.bos.record {
                self.bos_record_substep();
            }
            match self.higgs.mode {
                1 => self.higgs_abelian_substep(dt),
                2 => self.higgs_doublet_substep(dt),
                3 => self.higgs_adjoint_substep(dt),
                _ => {}
            }
        }
        if self.bos.record {
            self.bos_record_step();
        }
        if self.higgs.mode >= 2 {
            self.ym.reunitarize_periodic(self.dim * self.n);
        }
        self.em.invalidate_phases();
        self.t = self.t.wrapping_add(1);
    }

    fn higgs_apply_pins(&mut self) {
        if !self.higgs.has_pins {
            return;
        }
        let nf = self.higgs.nf;
        for i in 0..self.n {
            match self.higgs.pinned[i] {
                0 => {}
                1 => {
                    for k in 0..nf {
                        self.higgs.phi[i * nf + k] = self.higgs.pin_val[i * nf + k];
                        self.higgs.pi[i * nf + k] = 0.0;
                    }
                }
                _ => {
                    // solo la fase (abeliano): φ = |φ|·u con u fijo y π paralelo a u
                    let (ur, ui) = (self.higgs.pin_val[2 * i], self.higgs.pin_val[2 * i + 1]);
                    let a = (self.higgs.phi[2 * i] * ur + self.higgs.phi[2 * i + 1] * ui).max(0.0);
                    self.higgs.phi[2 * i] = a * ur;
                    self.higgs.phi[2 * i + 1] = a * ui;
                    let p = self.higgs.pi[2 * i] * ur + self.higgs.pi[2 * i + 1] * ui;
                    self.higgs.pi[2 * i] = p * ur;
                    self.higgs.pi[2 * i + 1] = p * ui;
                }
            }
        }
    }

    fn higgs_abelian_substep(&mut self, dt: f64) {
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        let n_planes = if dim == 2 { 1 } else { 3 };
        if self.em.e.len() < links
            || self.em.a.len() < links
            || self.higgs.phi.len() < 2 * n
            || self.higgs.pi.len() < 2 * n
        {
            return;
        }
        let q = self.higgs_q();
        let c2 = self.higgs_c2();
        let v2 = self.higgs.v * self.higgs.v;
        let lam = self.higgs.lambda;
        let damp = 1.0 - self.em.eta;
        if !self.higgs_refresh_phases() {
            return;
        }
        let mut plaq = std::mem::take(&mut self.higgs.plaq_buf);
        if !crate::util::try_resize_vec(&mut plaq, n_planes * n, 0.0) {
            self.higgs.plaq_buf = plaq;
            return;
        }
        let ph = std::mem::take(&mut self.higgs.ph);
        let phi = std::mem::take(&mut self.higgs.phi);
        let mut pi = std::mem::take(&mut self.higgs.pi);
        // π ← π + Δt·[c²·Σ_a (e^{−iqA_a(r)}φ(r+â) + e^{iqA_a(r−â)}φ(r−â) − 2φ) − 2λ(|φ|² − v²)φ]
        let dd = 2.0 * dim as f64;
        for i in 0..n {
            let (xr, xi) = (phi[2 * i], phi[2 * i + 1]);
            let (mut lr, mut li) = (-dd * xr, -dd * xi);
            for a in 0..dim {
                let ip = self.nb(i, a, 1);
                let im = self.nb(i, a, -1);
                let l = a * n + i;
                let (c, s) = (ph[2 * l], ph[2 * l + 1]);
                let (yr, yi) = (phi[2 * ip], phi[2 * ip + 1]);
                lr += c * yr + s * yi;
                li += c * yi - s * yr;
                let l2 = a * n + im;
                let (c2_, s2_) = (ph[2 * l2], ph[2 * l2 + 1]);
                let (zr, zi) = (phi[2 * im], phi[2 * im + 1]);
                lr += c2_ * zr - s2_ * zi;
                li += c2_ * zi + s2_ * zr;
            }
            let m2 = xr * xr + xi * xi - v2;
            pi[2 * i] = (pi[2 * i] + dt * (c2 * lr - 2.0 * lam * m2 * xr + 0.5 * self.higgs.bias)) * damp;
            pi[2 * i + 1] = (pi[2 * i + 1] + dt * (c2 * li - 2.0 * lam * m2 * xi)) * damp;
        }
        // E_a ← E_a + Δt·[κ·rot B − q·J_a], J_a = 2c²·Im(φ*(r)·e^{−iqA_a(r)}·φ(r+â))
        // `higgs_curl_from_plaq` solo lee `plaq`, así que `self.em.e[l]` se actualiza in-place.
        self.higgs_fill_plaq(&mut plaq);
        for a in 0..dim {
            for i in 0..n {
                let l = a * n + i;
                let ip = self.nb(i, a, 1);
                let (c, s) = (ph[2 * l], ph[2 * l + 1]);
                let (xr, xi) = (phi[2 * i], phi[2 * i + 1]);
                let (yr, yi) = (phi[2 * ip], phi[2 * ip + 1]);
                let (wr, wi) = (c * yr + s * yi, c * yi - s * yr);
                let j = 2.0 * c2 * (xr * wi - xi * wr);
                let curl = self.higgs_curl_from_plaq(&plaq, i, a);
                self.em.e[l] = (self.em.e[l] + dt * (curl - q * j)) * damp;
            }
        }
        self.higgs.plaq_buf = plaq;
        let mut phi = phi;
        for k in 0..2 * n {
            phi[k] += dt * pi[k];
        }
        for l in 0..links {
            self.em.a[l] -= dt * self.em.e[l];
        }
        self.em.invalidate_phases();
        self.higgs.phi = phi;
        self.higgs.pi = pi;
        self.higgs.ph = ph;
        self.higgs_apply_pins();
    }

    /// Multiplicación directa 2×2 `U·v` sobre el enlace SU(2) `l` sin materializar `Mat` 3×3.
    #[inline(always)]
    fn su2_apply_link(&self, l: usize, v: [C; 2]) -> [C; 2] {
        let m = &self.ym.u[8 * l..8 * l + 8];
        let u00 = cx(m[0], m[1]);
        let u01 = cx(m[2], m[3]);
        let u10 = cx(m[4], m[5]);
        let u11 = cx(m[6], m[7]);
        [u00 * v[0] + u01 * v[1], u10 * v[0] + u11 * v[1]]
    }

    /// Multiplicación directa 2×2 `U†·v` sobre el enlace SU(2) `l` sin materializar `Mat` 3×3.
    #[inline(always)]
    fn su2_apply_link_dag(&self, l: usize, v: [C; 2]) -> [C; 2] {
        let m = &self.ym.u[8 * l..8 * l + 8];
        let u00 = cx(m[0], -m[1]);
        let u01 = cx(m[2], -m[3]);
        let u10 = cx(m[4], -m[5]);
        let u11 = cx(m[6], -m[7]);
        [u00 * v[0] + u10 * v[1], u01 * v[0] + u11 * v[1]]
    }

    /// e^{−iqA_a(r)}·U_a(r)†·Φ(r+â) para el doblete (aritmética directa 2×2 sin `Mat` 3×3).
    #[inline(always)]
    fn doublet_w(&self, i: usize, a: usize, phi: &[f64]) -> [C; 2] {
        let n = self.n;
        let ip = self.nb(i, a, 1);
        let l = a * n + i;
        let v = [cx(phi[4 * ip], phi[4 * ip + 1]), cx(phi[4 * ip + 2], phi[4 * ip + 3])];
        let w = self.su2_apply_link_dag(l, v);
        let e = cx(self.higgs.ph[2 * l], -self.higgs.ph[2 * l + 1]);
        [w[0] * e, w[1] * e]
    }

    pub(crate) fn higgs_doublet_substep(&mut self, dt: f64) {
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        let n_planes = if dim == 2 { 1 } else { 3 };
        if self.em.e.len() < links
            || self.em.a.len() < links
            || self.higgs.phi.len() < 4 * n
            || self.higgs.pi.len() < 4 * n
            || self.ym.e.len() < 3 * links
            || self.ym.u.len() < 8 * links
            || self.ym.force.len() < 3 * links
        {
            return;
        }
        let q = self.higgs_q();
        let c2 = self.higgs_c2();
        let g2 = self.higgs.g * self.higgs.g;
        let v2 = self.higgs.v * self.higgs.v;
        let lam = self.higgs.lambda;
        let damp = 1.0 - self.em.eta;
        if !self.higgs_refresh_phases() {
            return;
        }
        let mut w_cache = std::mem::take(&mut self.higgs.work_buf);
        let mut plaq = std::mem::take(&mut self.higgs.plaq_buf);
        if !crate::util::try_resize_vec(&mut w_cache, 4 * links, 0.0)
            || !crate::util::try_resize_vec(&mut plaq, n_planes * n, 0.0)
        {
            self.higgs.plaq_buf = plaq;
            self.higgs.work_buf = w_cache;
            return;
        }
        let phi = std::mem::take(&mut self.higgs.phi);
        let mut pi = std::mem::take(&mut self.higgs.pi);
        let dd = 2.0 * dim as f64;
        for i in 0..n {
            let x = [cx(phi[4 * i], phi[4 * i + 1]), cx(phi[4 * i + 2], phi[4 * i + 3])];
            let mut lap = [x[0] * (-dd), x[1] * (-dd)];
            for a in 0..dim {
                let l = a * n + i;
                let w = self.doublet_w(i, a, &phi);
                w_cache[4 * l] = w[0].re;
                w_cache[4 * l + 1] = w[0].im;
                w_cache[4 * l + 2] = w[1].re;
                w_cache[4 * l + 3] = w[1].im;
                // e^{+iqA_a(r−â)}·U_a(r−â)·Φ(r−â)
                let im = self.nb(i, a, -1);
                let l2 = a * n + im;
                let z = self.su2_apply_link(
                    l2,
                    [cx(phi[4 * im], phi[4 * im + 1]), cx(phi[4 * im + 2], phi[4 * im + 3])],
                );
                let e = cx(self.higgs.ph[2 * l2], self.higgs.ph[2 * l2 + 1]);
                lap[0] += w[0] + z[0] * e;
                lap[1] += w[1] + z[1] * e;
            }
            let m2 = x[0].norm_sqr() + x[1].norm_sqr() - v2;
            for k in 0..2 {
                let f = lap[k] * c2 - x[k] * (2.0 * lam * m2);
                pi[4 * i + 2 * k] = (pi[4 * i + 2 * k] + dt * f.re) * damp;
                pi[4 * i + 2 * k + 1] = (pi[4 * i + 2 * k + 1] + dt * f.im) * damp;
            }
        }
        // fuerzas sobre los enlaces con los campos en t (plaquetas U(1) precalculadas y W reutilizado)
        self.ym_compute_force();
        self.higgs_fill_plaq(&mut plaq);
        for a in 0..dim {
            for i in 0..n {
                let l = a * n + i;
                let w0 = cx(w_cache[4 * l], w_cache[4 * l + 1]);
                let w1 = cx(w_cache[4 * l + 2], w_cache[4 * l + 3]);
                let x0c = cx(phi[4 * i], -phi[4 * i + 1]);
                let x1c = cx(phi[4 * i + 2], -phi[4 * i + 3]);
                // J^c = 2c²·Im(Φ†·T^c·w) con T^c = σ_c/2 en forma cerrada sin `sparse`; J^B = 2c²·Im(Φ†·w)
                let p00 = x0c * w0;
                let p11 = x1c * w1;
                let p01 = x0c * w1;
                let p10 = x1c * w0;
                let jb = p00.im + p11.im;
                let jt = [
                    c2 * (p01.im + p10.im),
                    c2 * (p10.re - p01.re),
                    c2 * (p00.im - p11.im),
                ];
                for (c, &jtc) in jt.iter().enumerate() {
                    let o = l * 3 + c;
                    self.ym.e[o] = (self.ym.e[o] + dt * (self.ym.force[o] - g2 * jtc)) * damp;
                }
                let curl = self.higgs_curl_from_plaq(&plaq, i, a);
                self.em.e[l] = (self.em.e[l] + dt * (curl - q * 2.0 * c2 * jb)) * damp;
            }
        }
        self.higgs.plaq_buf = plaq;
        self.higgs.work_buf = w_cache;
        let mut phi = phi;
        for k in 0..4 * n {
            phi[k] += dt * pi[k];
        }
        for l in 0..links {
            self.em.a[l] -= dt * self.em.e[l];
        }
        self.em.invalidate_phases();
        self.higgs_su2_link_update(dt);
        self.higgs.phi = phi;
        self.higgs.pi = pi;
        self.higgs_apply_pins();
    }

    /// U ← U·exp(−iΔt·Ẽ·T) en todos los enlaces que no estén congelados.
    fn higgs_su2_link_update(&mut self, dt: f64) {
        let links = self.dim * self.n;
        if self.ym.n == 2 {
            for l in 0..links {
                if self.higgs.has_frozen && self.higgs.frozen_link[l] != 0 {
                    continue;
                }
                let th = [self.ym.e[l * 3] * dt, self.ym.e[l * 3 + 1] * dt, self.ym.e[l * 3 + 2] * dt];
                let m = &mut self.ym.u[8 * l..8 * l + 8];
                let un = quat_mul(&quat_load(m), &quat_exp_minus_i(&th));
                quat_store(&un, m);
            }
            return;
        }
        let ng = self.ym.ng;
        let mut th = [0.0f64; 8];
        for l in 0..links {
            if self.higgs.has_frozen && self.higgs.frozen_link[l] != 0 {
                continue;
            }
            for (c, thc) in th.iter_mut().enumerate().take(ng) {
                *thc = self.ym.e[l * ng + c] * dt;
            }
            let ex = self.ym.alg.exp_minus_i(&th[..ng]);
            let u = self.ym.link(l).mul(&ex);
            self.ym.set_link(l, &u);
        }
    }

    /// Rotación adjunta SU(2) en cuaterniones: U†·(v·T)·U (componentes).
    #[inline(always)]
    fn adjoint_rot_dag(&self, l: usize, v: &[f64]) -> [f64; 3] {
        let q = quat_load(&self.ym.u[8 * l..8 * l + 8]);
        let r = quat_mul(&quat_mul(&quat_conj(&q), &[0.0, v[0], v[1], v[2]]), &q);
        [r[1], r[2], r[3]]
    }

    /// Rotación adjunta SU(2) en cuaterniones: U·(v·T)·U† (componentes).
    #[inline(always)]
    fn adjoint_rot(&self, l: usize, v: &[f64]) -> [f64; 3] {
        let q = quat_load(&self.ym.u[8 * l..8 * l + 8]);
        let r = quat_mul(&quat_mul(&q, &[0.0, v[0], v[1], v[2]]), &quat_conj(&q));
        [r[1], r[2], r[3]]
    }

    fn higgs_adjoint_substep(&mut self, dt: f64) {
        let n = self.n;
        let dim = self.dim;
        let c2 = self.higgs_c2();
        let g2 = self.higgs.g * self.higgs.g;
        let v2 = self.higgs.v * self.higgs.v;
        let lam = self.higgs.lambda;
        let damp = 1.0 - self.em.eta;
        let phi = std::mem::take(&mut self.higgs.phi);
        let mut pi = std::mem::take(&mut self.higgs.pi);
        // Precalcular X = U_a(r)†·Φ(r+â)·U_a(r) una sola vez por enlace
        let mut x_cache = std::mem::take(&mut self.higgs.work_buf);
        if !crate::util::try_resize_vec(&mut x_cache, 3 * dim * n, 0.0) {
            self.higgs.work_buf = x_cache;
            self.higgs.phi = phi;
            self.higgs.pi = pi;
            return;
        }
        for a in 0..dim {
            for i in 0..n {
                let l = a * n + i;
                let ip = self.nb(i, a, 1);
                let xv = self.adjoint_rot_dag(l, &phi[3 * ip..3 * ip + 3]);
                x_cache[3 * l..3 * l + 3].copy_from_slice(&xv);
            }
        }
        let dd = 2.0 * dim as f64;
        for i in 0..n {
            if self.higgs.has_pins && self.higgs.pinned[i] != 0 {
                continue;
            }
            let mut lap = [-dd * phi[3 * i], -dd * phi[3 * i + 1], -dd * phi[3 * i + 2]];
            for a in 0..dim {
                let l = a * n + i;
                for c in 0..3 {
                    lap[c] += x_cache[3 * l + c];
                }
                // U_a(r−â)·Φ(r−â)·U_a(r−â)†
                let im = self.nb(i, a, -1);
                let yv = self.adjoint_rot(a * n + im, &phi[3 * im..3 * im + 3]);
                for c in 0..3 {
                    lap[c] += yv[c];
                }
            }
            let m2 = phi[3 * i] * phi[3 * i] + phi[3 * i + 1] * phi[3 * i + 1] + phi[3 * i + 2] * phi[3 * i + 2] - v2;
            for c in 0..3 {
                pi[3 * i + c] = (pi[3 * i + c] + dt * (c2 * lap[c] - lam * m2 * phi[3 * i + c])) * damp;
            }
        }
        self.ym_compute_force();
        for a in 0..dim {
            for i in 0..n {
                let l = a * n + i;
                if self.higgs.has_frozen && self.higgs.frozen_link[l] != 0 {
                    for c in 0..3 {
                        self.ym.e[l * 3 + c] = 0.0;
                    }
                    continue;
                }
                let x = &x_cache[3 * l..3 * l + 3];
                let f = &phi[3 * i..3 * i + 3];
                // J^c = 2c²·Im Tr(T^c·[X, Φ]) = c²·(x × φ)^c
                let j = [
                    c2 * (x[1] * f[2] - x[2] * f[1]),
                    c2 * (x[2] * f[0] - x[0] * f[2]),
                    c2 * (x[0] * f[1] - x[1] * f[0]),
                ];
                for (c, &jc) in j.iter().enumerate() {
                    let o = l * 3 + c;
                    self.ym.e[o] = (self.ym.e[o] + dt * (self.ym.force[o] - g2 * jc)) * damp;
                }
            }
        }
        self.higgs.work_buf = x_cache;
        let mut phi = phi;
        for k in 0..3 * n {
            phi[k] += dt * pi[k];
        }
        self.higgs_su2_link_update(dt);
        self.higgs.phi = phi;
        self.higgs.pi = pi;
        self.higgs_apply_pins();
    }

    // ------------------------------------------------------------------ Gauss

    /// Ley de Gauss en la celda i: abeliano → [div E + 2q·Im(φ*π)]; doblete → [G^1, G^2, G^3, G_B];
    /// adjunto → G^c = [cov-div Ẽ]^c − g²·(φ × π)^c.
    pub(crate) fn higgs_gauss_at(&self, i: usize, out: &mut [f64]) {
        let n = self.n;
        match self.higgs.mode {
            1 => {
                let mut div = 0.0;
                for a in 0..self.dim {
                    div += self.em.e[a * n + i] - self.em.e[a * n + self.nb(i, a, -1)];
                }
                let (xr, xi) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
                let (pr, pim) = (self.higgs.pi[2 * i], self.higgs.pi[2 * i + 1]);
                out[0] = div + 2.0 * self.higgs_q() * (xr * pim - xi * pr);
            }
            2 => {
                self.ym_covdiv_at(i, out);
                let x = [cx(self.higgs.phi[4 * i], self.higgs.phi[4 * i + 1]), cx(self.higgs.phi[4 * i + 2], self.higgs.phi[4 * i + 3]), cx(0.0, 0.0)];
                let p = [cx(self.higgs.pi[4 * i], self.higgs.pi[4 * i + 1]), cx(self.higgs.pi[4 * i + 2], self.higgs.pi[4 * i + 3]), cx(0.0, 0.0)];
                let g2 = self.higgs.g * self.higgs.g;
                for (c, outc) in out.iter_mut().enumerate().take(3) {
                    let mut s = cx(0.0, 0.0);
                    for &(r, cc, t) in &self.ym.alg.sparse[c] {
                        s += x[r].conj() * t * p[cc];
                    }
                    *outc += 2.0 * g2 * s.im;
                }
                let mut div = 0.0;
                for a in 0..self.dim {
                    div += self.em.e[a * n + i] - self.em.e[a * n + self.nb(i, a, -1)];
                }
                let s = (x[0].conj() * p[0] + x[1].conj() * p[1]).im;
                out[3] = div + 2.0 * self.higgs_q() * s;
                if self.sm.active {
                    // fermiones del modelo estándar (§2.21): −g²·ρ₂ y −Σ g′Y_f·|ψ_f|²
                    let (ry, r2, _) = self.sm_charges_at(i);
                    for (outc, &r2c) in out.iter_mut().zip(&r2) {
                        *outc -= g2 * r2c;
                    }
                    out[3] -= ry;
                }
            }
            3 => {
                self.ym_covdiv_at(i, out);
                let f = &self.higgs.phi[3 * i..3 * i + 3];
                let p = &self.higgs.pi[3 * i..3 * i + 3];
                let g2 = self.higgs.g * self.higgs.g;
                out[0] -= g2 * (f[1] * p[2] - f[2] * p[1]);
                out[1] -= g2 * (f[2] * p[0] - f[0] * p[2]);
                out[2] -= g2 * (f[0] * p[1] - f[1] * p[0]);
            }
            _ => {}
        }
    }

    /// Σ_a [Ẽ_a(r) − Ad(U_a(r−â))·Ẽ_a(r−â)] (sin materia).
    pub(crate) fn ym_covdiv_at(&self, i: usize, out: &mut [f64]) {
        self.ym_field_covdiv_at(&self.ym, i, out);
    }

    fn higgs_gauss_width(&self) -> usize {
        match self.higgs.mode {
            1 => 1,
            2 => 4,
            _ => 3,
        }
    }

    fn higgs_gauss_ready(&self) -> bool {
        let n = self.n;
        let links = self.dim * n;
        match self.higgs.mode {
            1 => self.higgs.phi.len() >= 2 * n && self.higgs.pi.len() >= 2 * n && self.em.e.len() >= links,
            2 => {
                self.higgs.phi.len() >= 4 * n
                    && self.higgs.pi.len() >= 4 * n
                    && self.em.e.len() >= links
                    && self.ym.e.len() >= links * self.ym.ng
            }
            3 => self.higgs.phi.len() >= 3 * n && self.higgs.pi.len() >= 3 * n && self.ym.e.len() >= links * self.ym.ng,
            _ => false,
        }
    }

    /// Guarda la ley de Gauss actual como referencia (tras sembrar un estado).
    pub(crate) fn higgs_store_gauss_ref(&mut self) {
        if !self.higgs_gauss_ready() {
            return;
        }
        let n = self.n;
        let w = self.higgs_gauss_width();
        let mut g = std::mem::take(&mut self.higgs.g_ref);
        if !crate::util::try_resize_vec(&mut g, w * n, 0.0) {
            self.higgs.g_ref = g;
            return;
        }
        g.truncate(w * n);
        let mut tmp = [0.0f64; 8];
        for i in 0..n {
            self.higgs_gauss_at(i, &mut tmp);
            g[i * w..(i + 1) * w].copy_from_slice(&tmp[..w]);
        }
        self.higgs.g_ref = g;
    }

    pub(crate) fn higgs_gauss_residual_parts(&self) -> [f64; 2] {
        let w = self.higgs_gauss_width();
        if !self.higgs_gauss_ready() || self.higgs.g_ref.len() < w.saturating_mul(self.n) {
            return [0.0, 0.0];
        }
        let mut tmp = [0.0f64; 8];
        let mut worst = [0.0f64; 2];
        for i in 0..self.n {
            self.higgs_gauss_at(i, &mut tmp);
            for (c, &tc) in tmp.iter().enumerate().take(w) {
                let d = (tc - self.higgs.g_ref[i * w + c]).abs();
                let k = if self.higgs.mode == 2 && c == 3 { 1 } else { 0 };
                worst[k] = max_propagating_nan(worst[k], d);
            }
        }
        worst
    }

    // ------------------------------------------------------------------ energía

    /// |D_aφ|² del enlace (a, r) (abeliano y doblete).
    pub(crate) fn higgs_grad2(&self, i: usize, a: usize) -> f64 {
        let n = self.n;
        let ip = self.nb(i, a, 1);
        let l = a * n + i;
        let q = self.higgs_q();
        match self.higgs.mode {
            1 => {
                let (s, c) = (q * self.em.a[l]).sin_cos();
                let (yr, yi) = (self.higgs.phi[2 * ip], self.higgs.phi[2 * ip + 1]);
                let (wr, wi) = (c * yr + s * yi, c * yi - s * yr);
                (wr - self.higgs.phi[2 * i]).powi(2) + (wi - self.higgs.phi[2 * i + 1]).powi(2)
            }
            2 => {
                let v = [
                    cx(self.higgs.phi[4 * ip], self.higgs.phi[4 * ip + 1]),
                    cx(self.higgs.phi[4 * ip + 2], self.higgs.phi[4 * ip + 3]),
                ];
                let w = self.su2_apply_link_dag(l, v);
                let e = C::from_polar(1.0, -q * self.em.a[l]);
                (w[0] * e - cx(self.higgs.phi[4 * i], self.higgs.phi[4 * i + 1])).norm_sqr()
                    + (w[1] * e - cx(self.higgs.phi[4 * i + 2], self.higgs.phi[4 * i + 3])).norm_sqr()
            }
            3 => {
                let x = self.adjoint_rot_dag(l, &self.higgs.phi[3 * ip..3 * ip + 3]);
                (x[0] - self.higgs.phi[3 * i]).powi(2)
                    + (x[1] - self.higgs.phi[3 * i + 1]).powi(2)
                    + (x[2] - self.higgs.phi[3 * i + 2]).powi(2)
            }
            _ => 0.0,
        }
    }

    /// Densidad de energía por celda (enlaces y plaquetas con esquina en la celda) en
    /// `higgs.energy_density`; devuelve la total.
    pub(crate) fn higgs_compute_energy_density(&mut self) -> f64 {
        let n = self.n;
        let dim = self.dim;
        let c2 = self.higgs_c2();
        let v2 = self.higgs.v * self.higgs.v;
        let lam = self.higgs.lambda;
        let q = self.higgs_q();
        let kap = self.em.kappa;
        let nf = self.higgs.nf;
        let inv_g2 = if self.higgs.mode >= 2 && self.higgs.g.abs() > 1e-15 { 1.0 / (self.higgs.g * self.higgs.g) } else { 0.0 };
        let mut dens = std::mem::take(&mut self.higgs.energy_density);
        dens.resize(n, 0.0);
        let mut total = 0.0;
        for (i, d_cell) in dens.iter_mut().enumerate().take(n) {
            let mut e = 0.0;
            let p2: f64 = self.higgs.pi[nf * i..nf * (i + 1)].iter().map(|v| v * v).sum();
            let f2: f64 = self.higgs.phi[nf * i..nf * (i + 1)].iter().map(|v| v * v).sum();
            let mut grad = 0.0;
            for a in 0..dim {
                grad += self.higgs_grad2(i, a);
            }
            if self.higgs.mode == 3 {
                e += 0.5 * p2 + 0.5 * c2 * grad + 0.25 * lam * (f2 - v2).powi(2);
            } else {
                e += p2 + c2 * grad + lam * (f2 - v2).powi(2);
                if self.higgs.mode == 1 && self.higgs.bias != 0.0 {
                    e -= self.higgs.bias * self.higgs.phi[2 * i];
                }
            }
            // U(1)
            if self.higgs.mode <= 2 {
                for a in 0..dim {
                    e += 0.5 * self.em.e[a * n + i].powi(2);
                    for b in (a + 1)..dim {
                        let bb = self.higgs_bt(i, a, b);
                        e += if self.em.compact && q.abs() > 1e-15 { kap * (1.0 - (q * bb).cos()) / (q * q) } else { 0.5 * kap * bb * bb };
                    }
                }
            }
            // SU(2), normalizada con 1/g²
            if self.higgs.mode >= 2 {
                let mut eg = 0.0;
                for a in 0..dim {
                    for c in 0..3 {
                        eg += 0.5 * self.ym.e[(a * n + i) * 3 + c].powi(2);
                    }
                    for b in (a + 1)..dim {
                        eg += 2.0 * kap * (2.0 - self.ym_plaq_p(i, a, b).trace().re);
                    }
                }
                e += inv_g2 * eg;
            }
            *d_cell = e as f32;
            total += e;
        }
        self.higgs.energy_density = dens;
        total
    }

    // ------------------------------------------------------------------ vórtices

    /// Número de vórtice invariante gauge de la plaqueta xy en r (abeliano).
    pub(crate) fn higgs_winding(&self, i: usize) -> i32 {
        let n = self.n;
        let q = self.higgs_q();
        let ix = self.nb(i, 0, 1);
        let iy = self.nb(i, 1, 1);
        let ixy = self.nb(ix, 1, 1);
        let f = |k: usize| cx(self.higgs.phi[2 * k], self.higgs.phi[2 * k + 1]);
        // arg(φ*(r)·e^{−iqA_a(r)}·φ(r+â)) para cada borde orientado
        let link = |from: usize, to: usize, l: usize| -> f64 { (f(from).conj() * C::from_polar(1.0, -q * self.em.a[l]) * f(to)).arg() };
        let s = link(i, ix, i) + link(ix, ixy, n + ix) - link(iy, ixy, iy) - link(i, iy, n + i);
        // con la energía compacta, qB solo está definido módulo 2π (la costura del gauge de Landau
        // lleva qB − 2πn): se toma en (−π, π]
        let qb = q * self.higgs_bt(i, 0, 1);
        let qb = if self.em.compact { crate::util::wrap_angle(qb) } else { qb };
        ((s + qb) / (2.0 * PI)).round() as i32
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.12: 0 = desactivado, 1 = abeliano (U(1)), 2 = doblete SU(2)×U(1). Pone φ = v (o
    /// Φ = (0, v)), π = 0 y los campos a cero; la materia queda en pausa. Usa q, κ = c² y s del
    /// modo electromagnetismo (y g, g′ de `set_electroweak_couplings` en el doblete).
    pub fn set_higgs(&mut self, mode: u32, v: f32, lambda: f32) {
        self.message.clear();
        if mode == 3 {
            self.set_message("El Higgs adjunto se activa con set_adjoint_higgs (§2.12, 3D).");
            return;
        }
        if mode == 0 && self.sm.active {
            self.set_message("No se puede desactivar el Higgs mientras el modelo estándar esté activo.");
            return;
        }
        if mode == 0 && self.higgs.mode == 0 {
            return;
        }
        if mode != 0 && self.scenario != 0 {
            self.set_message("El campo de Higgs se usa en el escenario materia (la materia queda en pausa).");
            return;
        }
        let v_new = crate::util::clamp_finite(v as f64, 0.0, 10.0, 1.0);
        let lam_new = crate::util::clamp_finite(lambda as f64, 0.0, 10.0, 0.0);
        match mode {
            0 => {
                let was_su2 = self.higgs.mode >= 2 || self.ncol > 1;
                self.higgs = HiggsField::new();
                self.higgs.v = v_new;
                self.higgs.lambda = lam_new;
                self.bos.record = false;
                if was_su2 {
                    self.resize_colour(1);
                }
                self.em = crate::em::EmField::new(self.w, self.h, self.d);
                self.sync_engine();
                self.clear();
                return;
            }
            1 => {
                if !self.check_mode_budget(self.estimate_higgs_bytes(2), "Higgs abeliano") {
                    return;
                }
                if self.ncol > 1 {
                    self.resize_colour_gauge_only(1);
                }
                if !self.higgs_alloc(2) {
                    self.higgs = HiggsField::new();
                    self.sync_engine();
                    return;
                }
                self.higgs.v = v_new;
                self.higgs.lambda = lam_new;
                self.higgs.mode = 1;
                self.higgs.bias = 0.0;
                let n = self.n;
                for i in 0..n {
                    self.higgs.phi[2 * i] = self.higgs.v;
                }
            }
            _ => {
                let total_bytes = self
                    .estimate_colour_bytes_gauge_only(2)
                    .and_then(|c| self.estimate_higgs_bytes(4).and_then(|h| c.checked_add(h)));
                if !self.check_mode_budget(total_bytes, "Higgs doblete SU(2)×U(1)") {
                    return;
                }
                if self.ncol != 2 {
                    if !self.resize_colour_gauge_only(2) {
                        return;
                    }
                } else {
                    self.ym = crate::yangmills::YmField::new(1, self.dim, 0);
                    let Some(ym) = crate::yangmills::YmField::try_new(2, self.dim, self.n) else {
                        self.ncol = 1;
                        self.sync_engine();
                        self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                        return;
                    };
                    self.ym = ym;
                }
                if !self.higgs_alloc(4) {
                    self.higgs = HiggsField::new();
                    if self.ncol > 1 {
                        self.ncol = 1;
                        self.ym = crate::yangmills::YmField::new(1, self.dim, 0);
                    }
                    self.sync_engine();
                    return;
                }
                self.e_cap = 0.0;
                self.higgs.v = v_new;
                self.higgs.lambda = lam_new;
                self.higgs.mode = 2;
                self.em.q = 0.5 * self.higgs.gp;
                let n = self.n;
                for i in 0..n {
                    self.higgs.phi[4 * i + 2] = self.higgs.v;
                }
            }
        }
        self.higgs_enforce_cfl();
        self.bos.record = false;
        self.sync_engine();
        self.clear();
        if !self.ensure_em_buffers() {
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
        for v in self.em.a.iter_mut() {
            *v = 0.0;
        }
        for v in self.em.e.iter_mut() {
            *v = 0.0;
        }
        self.em.has_ext = false;
        self.em.has_j_ext = false;
        for v in self.em.rho_ext.iter_mut() {
            *v = 0.0;
        }
        self.em.markers.clear();
        self.higgs_store_gauss_ref();
        self.em.invalidate_phases();
    }

    pub fn higgs_mode(&self) -> u32 {
        self.higgs.mode
    }

    pub fn higgs_g(&self) -> f64 {
        self.higgs.g
    }

    pub fn higgs_gp(&self) -> f64 {
        self.higgs.gp
    }

    /// Doblete: SU(2) con g y U(1)_Y con g′ (la carga U(1) del Higgs es g′/2).
    pub fn set_electroweak_couplings(&mut self, g: f32, g_prime: f32) {
        self.message.clear();
        if self.sm.active {
            self.set_message("En el modelo estándar los acoplamientos electrodébiles se configuran con set_scenario_sm.");
            return;
        }
        if !(g.is_finite() && g_prime.is_finite()) {
            return;
        }
        let prev_kappa = self.em.kappa;
        let prev_lambda = self.higgs.lambda;
        self.higgs.g = g.clamp(-10.0, 10.0) as f64;
        self.higgs.gp = g_prime.clamp(-10.0, 10.0) as f64;
        if self.higgs.mode >= 2 {
            if self.higgs.mode == 2 {
                self.em.q = 0.5 * self.higgs.gp;
                self.em.invalidate_phases();
            }
            self.higgs_enforce_cfl();
            self.higgs_store_gauss_ref();
            if self.bos.record && (self.em.kappa != prev_kappa || self.higgs.lambda != prev_lambda) {
                self.bos.record = false;
            }
        }
    }

    /// U(1) de Wilson, (κ/q²)·Σ(1 − cos qB): necesaria para meter flujo neto en el toro.
    pub fn set_compact_magnetic_energy(&mut self, compact: bool) {
        self.em.compact = compact;
    }

    pub fn compact_magnetic_energy(&self) -> bool {
        self.em.compact
    }

    /// n cuantos 2π/q repartidos uniformemente (gauge de Landau con costura). Exige la energía
    /// compacta: con la no compacta, el flujo total de cada plano es exactamente cero.
    pub fn set_uniform_flux(&mut self, n_flux: i32) {
        if !self.em.compact {
            self.set_message("El flujo neto en el toro exige la energía magnética compacta (§2.12).");
            return;
        }
        self.set_uniform_magnetic_field(n_flux);
    }

    /// 3D: dos monopolos magnéticos externos de carga ±2π/q unidos por una cuerda de Dirac fija a
    /// lo largo de z, en la columna (x, y), entre z y z + length. El Higgs no la ve (flujo 2π/q).
    pub fn add_monopole_pair(&mut self, x: i32, y: i32, z: i32, length: u32) {
        self.message.clear();
        if self.dim != 3 || self.higgs.mode != 1 {
            self.set_message("Los monopolos externos son del Higgs abeliano en 3D.");
            return;
        }
        let q = if self.higgs_q() != 0.0 { self.higgs_q() } else { 1.0 };
        let flux = 2.0 * PI / q;
        let len = length.min((self.d as u32).saturating_mul(4).max(1)).min(4096) as i32;
        for k in 0..len {
            let i = self.wrap_cell(x, y, z.wrapping_add(k));
            self.higgs.string_b[i] += flux;
        }
        self.higgs.has_string = true;
    }

    /// Flujo total (B[A] + cuerdas) por el plano z = cte, en unidades de 2π/q.
    pub fn higgs_plane_flux(&self, z: i32) -> f64 {
        let q = if self.higgs_q() != 0.0 { self.higgs_q() } else { 1.0 };
        let zz = if self.dim == 3 { crate::util::wrap_i(z, self.d) } else { 0 };
        let mut s = 0.0;
        for y in 0..self.h {
            for x in 0..self.w {
                s += self.higgs_bt(self.idx(x, y, zz), 0, 1);
            }
        }
        s * q / (2.0 * PI)
    }

    /// Cuenta los vórtices por el número invariante de plaqueta (en 3D, en el corte z = slice).
    pub fn higgs_vortex_count(&mut self) -> u32 {
        self.higgs.vortices.clear();
        if self.higgs.mode != 1 {
            return 0;
        }
        let z = if self.dim == 3 { self.slice } else { 0 };
        for y in 0..self.h {
            for x in 0..self.w {
                let i = self.idx(x, y, z);
                let w = self.higgs_winding(i);
                if w != 0 && self.higgs.vortices.len() < 3 * 4096 {
                    self.higgs.vortices.push(x as f32 + 0.5);
                    self.higgs.vortices.push(y as f32 + 0.5);
                    self.higgs.vortices.push(w as f32);
                }
            }
        }
        (self.higgs.vortices.len() / 3) as u32
    }

    /// n × 3 floats: [x, y, devanado] del último `higgs_vortex_count`.
    pub fn higgs_vortices_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.higgs.vortices)
    }

    pub fn higgs_vortices_len(&self) -> u32 {
        self.higgs.vortices.len() as u32
    }

    /// Σ|π|² + c²Σ|Dφ|² + λΣ(|φ|² − v²)² + la energía de los campos gauge (SU(2) con 1/g²).
    /// En el adjunto: ½Σπ² + ½c²Σ|DΦ|² + λ/4·Σ(|φ|² − v²)² + la energía gauge.
    pub fn higgs_energy(&mut self) -> f64 {
        if self.higgs.mode == 0 {
            return 0.0;
        }
        self.higgs_compute_energy_density()
    }

    /// Energía dentro de la esfera (círculo en 2D) de radio r alrededor de (x, y, z).
    pub fn higgs_energy_in_sphere(&mut self, x: f32, y: f32, z: f32, radius: f32) -> f64 {
        if self.higgs.mode == 0 || !(x.is_finite() && y.is_finite() && z.is_finite() && radius.is_finite()) || radius <= 0.0 {
            return 0.0;
        }
        self.higgs_compute_energy_density();
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let r2 = (radius as f64).powi(2);
        let mut s = 0.0;
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 - x as f64, dims[0]);
            let dy = min_image(py as f64 - y as f64, dims[1]);
            let dz = if self.dim == 3 { min_image(pz as f64 - z as f64, dims[2]) } else { 0.0 };
            if dx * dx + dy * dy + dz * dz < r2 {
                s += self.higgs.energy_density[i] as f64;
            }
        }
        s
    }
}

impl QuantumSpacetimeUniverse {
    pub fn higgs_energy_density_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.higgs.energy_density)
    }

    pub fn higgs_energy_density_len(&self) -> u32 {
        self.higgs.energy_density.len() as u32
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Residuo de Gauss del Higgs: [SU(2) o abeliano, U(1) del doblete].
    pub fn higgs_gauss_residuals(&self) -> Vec<f64> {
        if self.higgs.mode == 0 {
            return vec![0.0, 0.0];
        }
        self.higgs_gauss_residual_parts().to_vec()
    }

    /// Componente k del campo de Higgs en una celda (abeliano: Re, Im; doblete: Re Φ₁, Im Φ₁,
    /// Re Φ₂, Im Φ₂; adjunto: φ¹, φ², φ³).
    pub fn higgs_phi_at(&self, x: i32, y: i32, z: i32, k: u32) -> f64 {
        if self.higgs.mode == 0 {
            return 0.0;
        }
        let i = self.wrap_cell(x, y, z);
        let k = (k as usize).min(self.higgs.nf - 1);
        self.higgs.phi[i * self.higgs.nf + k]
    }
}

impl QuantumSpacetimeUniverse {
    /// |φ| en una celda.
    pub fn higgs_abs_at(&self, x: i32, y: i32, z: i32) -> f64 {
        if self.higgs.mode == 0 {
            return 0.0;
        }
        let i = self.wrap_cell(x, y, z);
        let nf = self.higgs.nf;
        self.higgs.phi[i * nf..(i + 1) * nf].iter().map(|v| v * v).sum::<f64>().sqrt()
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Masas del vacío: abeliano [m_γ, m_H, λ_L, ξ_H]; doblete [M_W, M_Z, cos θ_W, m_H];
    /// adjunto [m_W, m_H, 4πκv/g, 0].
    pub fn higgs_masses(&self) -> Vec<f64> {
        let c2 = self.higgs_c2();
        let v = self.higgs.v;
        let lam = self.higgs.lambda;
        match self.higgs.mode {
            1 => {
                let q = self.higgs_q();
                let mg = (2.0 * c2 * q * q * v * v).sqrt();
                let mh = (4.0 * lam * v * v).sqrt();
                let c = c2.sqrt();
                vec![mg, mh, if mg > 0.0 { c / mg } else { f64::INFINITY }, if mh > 0.0 { c / mh } else { f64::INFINITY }]
            }
            2 => {
                let (g, gp) = (self.higgs.g.abs(), self.higgs.gp.abs());
                let mw = (c2 * g * g * v * v / 2.0).sqrt();
                let mz = (c2 * (g * g + gp * gp) * v * v / 2.0).sqrt();
                let gn = (g * g + gp * gp).sqrt();
                let cw = if gn > 1e-15 { g / gn } else { 1.0 };
                vec![mw, mz, cw, (4.0 * lam * v * v).sqrt()]
            }
            3 => {
                let g = self.higgs.g.abs();
                let mono = if g > 1e-15 { 4.0 * PI * self.em.kappa * v / g } else { f64::INFINITY };
                vec![c2.sqrt() * g * v, (2.0 * lam).sqrt() * v, mono, 0.0]
            }
            _ => vec![0.0; 4],
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// Siembra φ = v + amp_phi·ruido complejo y π = amp_pi·ruido (y lo guarda como referencia de
    /// Gauss): el estado aleatorio de los tests de Gauss.
    pub fn seed_higgs_random(&mut self, amp_phi: f32, amp_pi: f32, seed: u32) {
        if self.higgs.mode == 0 || !(amp_phi.is_finite() && amp_pi.is_finite()) {
            return;
        }
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x4166_5300);
        let nf = self.higgs.nf;
        let v = self.higgs.v;
        for i in 0..self.n {
            for k in 0..nf {
                let base = match (self.higgs.mode, k) {
                    (1, 0) | (2, 2) => v,
                    (3, 2) => v,
                    _ => 0.0,
                };
                self.higgs.phi[i * nf + k] = base + amp_phi as f64 * rng.gauss();
                self.higgs.pi[i * nf + k] = amp_pi as f64 * rng.gauss();
            }
        }
        self.higgs_store_gauss_ref();
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Ruido en φ (φ += amp·ruido) sin tocar π: la semilla de las relajaciones.
    pub fn add_higgs_noise(&mut self, amp: f32, seed: u32) {
        if self.higgs.mode == 0 || !amp.is_finite() {
            return;
        }
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x4e01_5e00);
        for v in self.higgs.phi.iter_mut() {
            *v += amp as f64 * rng.gauss();
        }
        self.higgs_store_gauss_ref();
    }

    /// Onda estacionaria de amplitud `amp` con k = 2π·k_index/W a lo largo de x.
    /// Abeliano: 0 = fotón (A_y), 1 = Higgs (|φ|), 2 = fase de φ.
    /// Doblete: 0 = W¹ (U_y), 1 = W³ (U_y), 2 = B (A_y), 3 = Higgs (Φ₂).
    pub fn seed_higgs_wave(&mut self, kind: u32, k_index: u32, amp: f32) {
        if self.higgs.mode == 0 || self.dim < 2 || !amp.is_finite() {
            return;
        }
        let n = self.n;
        if !self.ensure_em_buffers() || self.em.a.len() < 2 * n {
            return;
        }
        let phi_ok = match self.higgs.mode {
            1 => self.higgs.phi.len() >= 2 * n,
            2 => self.higgs.phi.len() >= 4 * n && self.ym.u.len() >= 8 * self.dim * n,
            _ => true,
        };
        if !phi_ok {
            return;
        }
        let k = 2.0 * PI * k_index as f64 / self.w as f64;
        let amp = amp as f64;
        for i in 0..n {
            let (x, _, _) = self.coords(i);
            let c = (k * x as f64).cos();
            match (self.higgs.mode, kind) {
                (1, 0) | (2, 2) => self.em.a[n + i] += amp * c,
                (1, 1) => self.higgs.phi[2 * i] += amp * c,
                (1, 2) => {
                    let (s, co) = (amp * c).sin_cos();
                    let (r, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
                    self.higgs.phi[2 * i] = r * co - im * s;
                    self.higgs.phi[2 * i + 1] = r * s + im * co;
                }
                (2, 0) | (2, 1) => {
                    let mut th = [0.0f64; 3];
                    th[if kind == 0 { 0 } else { 2 }] = amp * c;
                    let ex = self.ym.alg.exp_minus_i(&th);
                    let u = self.ym.link(n + i).mul(&ex);
                    self.ym.set_link(n + i, &u);
                }
                (2, 3) => self.higgs.phi[4 * i + 2] += amp * c,
                _ => {}
            }
        }
        self.em.invalidate_phases();
        self.higgs_store_gauss_ref();
    }

    /// Vórtice de devanado w en (x, y): φ ← φ·f(r)·e^{iwθ}, con θ la suma de imágenes del toro
    /// y f(r) = r/√(r² + core²). La carga total del toro debe ser 0 para que la fase sea periódica.
    pub fn imprint_higgs_vortex(&mut self, x: f32, y: f32, winding: i32, core: f32) {
        if self.higgs.mode != 1 || !(x.is_finite() && y.is_finite() && core.is_finite()) {
            return;
        }
        let (w, h) = (self.w as f64, self.h as f64);
        let xw = (x as f64).rem_euclid(w);
        let yw = (y as f64).rem_euclid(h);
        let core2 = (core as f64).powi(2).max(1e-6);
        for i in 0..self.n {
            let (px, py, _) = self.coords(i);
            let (pr, pi) = crate::util::periodic_vortex_phase_unit(px as f64 - xw, py as f64 - yw, w, h, 4);
            let dx = min_image(px as f64 - xw, w);
            let dy = min_image(py as f64 - yw, h);
            let r2 = dx * dx + dy * dy;
            let f = (r2 / (r2 + core2)).sqrt();
            let (c, s) = crate::util::complex_powi_unit(pr, pi, winding);
            let (re, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
            self.higgs.phi[2 * i] = f * (re * c - im * s);
            self.higgs.phi[2 * i + 1] = f * (re * s + im * c);
        }
        self.higgs_store_gauss_ref();
    }

    /// Fija φ (y π = 0) en las celdas a menos de `radius` de (x, y, z), con su valor actual:
    /// los núcleos fijados de §3.9.
    pub fn pin_higgs_cells(&mut self, x: f32, y: f32, z: f32, radius: f32) {
        if self.higgs.mode == 0 || !(x.is_finite() && y.is_finite() && z.is_finite() && radius.is_finite()) || radius < 0.0 {
            return;
        }
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let nf = self.higgs.nf;
        let r2 = (radius as f64).powi(2);
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 - x as f64, dims[0]);
            let dy = min_image(py as f64 - y as f64, dims[1]);
            let dz = if self.dim == 3 { min_image(pz as f64 - z as f64, dims[2]) } else { 0.0 };
            if dx * dx + dy * dy + dz * dz <= r2 {
                self.higgs.pinned[i] = 1;
                for k in 0..nf {
                    self.higgs.pin_val[i * nf + k] = self.higgs.phi[i * nf + k];
                    self.higgs.pi[i * nf + k] = 0.0;
                }
                self.higgs.has_pins = true;
            }
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// Fija solo la fase de φ (abeliano) en las celdas a menos de `radius` de (x, y): el devanado
    /// alrededor de la plaqueta, y con él la posición del vórtice, queda fijo, pero |φ| y los
    /// campos gauge se relajan libremente (fijar el valor entero sesga la energía del núcleo).
    pub fn pin_higgs_phase(&mut self, x: f32, y: f32, radius: f32) {
        if self.higgs.mode != 1 || !(x.is_finite() && y.is_finite() && radius.is_finite()) || radius < 0.0 {
            return;
        }
        let dims = [self.w as f64, self.h as f64];
        let r2 = (radius as f64).powi(2);
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            if self.dim == 3 && pz != self.slice {
                continue;
            }
            let dx = min_image(px as f64 - x as f64, dims[0]);
            let dy = min_image(py as f64 - y as f64, dims[1]);
            if dx * dx + dy * dy <= r2 {
                let (re, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
                let a = re.hypot(im);
                if a <= 1e-12 || !a.is_finite() {
                    continue;
                }
                self.higgs.pinned[i] = 2;
                self.higgs.pin_val[2 * i] = re / a;
                self.higgs.pin_val[2 * i + 1] = im / a;
                self.higgs.has_pins = true;
            }
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Perfil radial de |φ| alrededor de (x, y) (2D, abeliano o cualquier modo): pares
    /// [r₀, |φ|₀, r₁, |φ|₁, …] en los radios discretos de las celdas, hasta rmax.
    pub fn higgs_radial_profile(&self, x: f32, y: f32, rmax: f32) -> Vec<f64> {
        if self.higgs.mode == 0 || !(x.is_finite() && y.is_finite() && rmax.is_finite()) || rmax < 0.0 {
            return Vec::new();
        }
        let (w, h) = (self.w as f64, self.h as f64);
        let z = if self.dim == 3 { self.slice } else { 0 };
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for py in 0..self.h {
            for px in 0..self.w {
                let r = min_image(px as f64 - x as f64, w).hypot(min_image(py as f64 - y as f64, h));
                if r <= rmax as f64 {
                    if pts.len() == pts.capacity() && pts.try_reserve(pts.len().clamp(64, 4096)).is_err() {
                        return Vec::new();
                    }
                    pts.push((r, self.higgs_abs_at(px as i32, py as i32, z as i32)));
                }
            }
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = Vec::new();
        let mut k = 0;
        while k < pts.len() {
            let r = pts[k].0;
            let (mut s, mut c) = (0.0, 0.0);
            while k < pts.len() && (pts[k].0 - r).abs() < 1e-9 {
                s += pts[k].1;
                c += 1.0;
                k += 1;
            }
            if out.try_reserve(2).is_err() {
                return Vec::new();
            }
            out.push(r);
            out.push(s / c);
        }
        out
    }

    /// Pone |φ| = a en una celda conservando su fase (abeliano).
    pub fn set_higgs_abs(&mut self, x: i32, y: i32, z: i32, a: f32) {
        if self.higgs.mode != 1 || !a.is_finite() {
            return;
        }
        let i = self.wrap_cell(x, y, z);
        let (re, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
        let m = re.hypot(im);
        let (ur, ui) = if m > 1e-300 { (re / m, im / m) } else { (1.0, 0.0) };
        self.higgs.phi[2 * i] = a as f64 * ur;
        self.higgs.phi[2 * i + 1] = a as f64 * ui;
    }

    pub fn clear_higgs_pins(&mut self) {
        for v in self.higgs.pinned.iter_mut() {
            *v = 0;
        }
        self.higgs.has_pins = false;
    }

    /// §3.9: empujón covariante de lo que hay en el rectángulo [x0, x1) × [y0, y1) (2D, abeliano):
    /// π = −v·Dφ (diferencia centrada covariante), E = −v × B, y la ley de Gauss restaurada con una
    /// corrección longitudinal (FFT).
    pub fn boost_higgs_region(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, vx: f32, vy: f32) {
        if self.higgs.mode != 1 || self.dim != 2 || !(vx.is_finite() && vy.is_finite()) {
            return;
        }
        let n = self.n;
        let q = self.higgs_q();
        let (vx, vy) = (vx as f64, vy as f64);
        let inside = |x: usize, y: usize| -> bool {
            let (x, y) = (x as i32, y as i32);
            x >= x0 && x < x1 && y >= y0 && y < y1
        };
        // Mover temporalmente `higgs.phi` (O(1) sin clonar 16·N bytes; solo se lee en el bucle).
        let phi = std::mem::take(&mut self.higgs.phi);
        let f = |k: usize| cx(phi[2 * k], phi[2 * k + 1]);
        for i in 0..n {
            let (x, y, _) = self.coords(i);
            if !inside(x, y) {
                continue;
            }
            // D_aφ centrada: [e^{−iqA_a(r)}φ(r+â) − e^{iqA_a(r−â)}φ(r−â)]/2
            let mut d = [cx(0.0, 0.0); 2];
            for (a, da) in d.iter_mut().enumerate() {
                let ip = self.nb(i, a, 1);
                let im = self.nb(i, a, -1);
                let fw = C::from_polar(1.0, -q * self.em.a[a * n + i]) * f(ip);
                let bw = C::from_polar(1.0, q * self.em.a[a * n + im]) * f(im);
                *da = (fw - bw) * 0.5;
            }
            let p = -(d[0] * vx + d[1] * vy);
            self.higgs.pi[2 * i] = p.re;
            self.higgs.pi[2 * i + 1] = p.im;
            // E = −v × B con B = B_xy envuelto módulo 2π/q en modo compacto (evita pico de costura de Landau)
            let wrapped_b = |cell: usize| -> f64 {
                let bb = self.plaquette_b(cell, 0, 1);
                if self.em.compact && q != 0.0 {
                    crate::util::wrap_angle(q * bb) / q
                } else {
                    bb
                }
            };
            let b_here = wrapped_b(i);
            let b_y = 0.5 * (b_here + wrapped_b(self.nb(i, 1, -1)));
            let b_x = 0.5 * (b_here + wrapped_b(self.nb(i, 0, -1)));
            self.em.e[i] = -vy * b_y;
            self.em.e[n + i] = vx * b_x;
        }
        self.higgs.phi = phi;
        // restaura G = G_ref con un campo longitudinal
        let mut src = vec![0.0f64; n];
        let mut tmp = [0.0f64; 8];
        for (i, s_i) in src.iter_mut().enumerate().take(n) {
            self.higgs_gauss_at(i, &mut tmp);
            *s_i = -(tmp[0] - self.higgs.g_ref[i]);
        }
        self.em_add_gradient_field(&src);
    }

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
        // Desplazamientos sin imagen mínima (el par está centrado en la caja): en las costuras
        // φ̂ = ẑ por los dos lados. El giro se amortigua lejos del eje, Θ·exp(−ρ²/2σ²) con σ = d/2,
        // para que la cola dipolar no deje un salto en las costuras x e y del toro; cerca de los
        // polos el campo (y su grado topológico) no cambia.
        let sig2 = 2.0 * (0.5 * d as f64).powi(2).max(1.0);
        let hat = |p: [f64; 3]| -> ([f64; 3], f64) {
            let r1 = [p[0] - p1[0], p[1] - p1[1], p[2] - p1[2]];
            let r2 = [p[0] - p2[0], p[1] - p2[1], p[2] - p2[2]];
            let n1 = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt().max(1e-9);
            let n2 = (r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]).sqrt().max(1e-9);
            let th1 = (r1[2] / n1).clamp(-1.0, 1.0).acos();
            let th2 = (r2[2] / n2).clamp(-1.0, 1.0).acos();
            let rho2 = r1[0] * r1[0] + r1[1] * r1[1];
            let big = (th1 - th2) * (-rho2 / sig2).exp();
            let ph = r1[1].atan2(r1[0]);
            let dir = [big.sin() * ph.cos(), big.sin() * ph.sin(), big.cos()];
            let h = (n1 * mw).tanh() * (n2 * mw).tanh();
            (dir, h)
        };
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

/// Símbolo de Levi-Civita ε_ijk.
#[inline(always)]
fn levi(i: usize, j: usize, k: usize) -> f64 {
    match (i, j, k) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}
