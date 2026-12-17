//! Mecanismo de Higgs clásico (§2.12): un campo escalar aparte, acoplado a los enlaces de §2.9
//! (U(1)) y de §2.11 (SU(2)). La materia de la caminata queda en pausa mientras está activo.
//! - Abeliano: φ ∈ ℂ con carga q, D_aφ = e^{−iqA_a(r)}·φ(r+â) − φ(r).
//! - Doblete SU(2)×U(1)_Y: Φ ∈ ℂ², D_aΦ = e^{−i(g′/2)A_a(r)}·U_a(r)†·Φ(r+â) − Φ(r).
//! - Adjunto (3D, monopolo de 't Hooft–Polyakov): Φ = φ^c·T^c, D_aΦ = U_a(r)†·Φ(r+â)·U_a(r) − Φ(r).
//!
//! Leapfrog con Δt = 1/s: π ← π + Δt·F_φ; E ← E + Δt·(F_gauge − q·J); φ ← φ + Δt·π; A ← A − Δt·E
//! (U ← U·exp(−iΔt·Ẽ·T)). Las leyes de Gauss (div E + 2q·Im(φ*π) y sus versiones no abelianas)
//! se conservan exactamente. Es el Higgs clásico real, puesto a mano, como en el modelo estándar.

mod api;
mod dynamics;
mod monopole;

use crate::QuantumSpacetimeUniverse;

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
pub(super) fn plane(a: usize, b: usize) -> usize {
    a + b - 1
}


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
    pub(super) fn higgs_c2(&self) -> f64 {
        self.em.kappa
    }

    /// Carga U(1) que ve el Higgs: q (abeliano) o g′/2 (doblete).
    #[inline(always)]
    pub(super) fn higgs_q(&self) -> f64 {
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
    pub(super) fn higgs_fill_plaq(&self, plaq: &mut [f64]) {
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
    pub(super) fn higgs_curl_from_plaq(&self, plaq: &[f64], i: usize, a: usize) -> f64 {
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

    pub(super) fn higgs_refresh_phases(&mut self) -> bool {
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
}

/// Ansatz de Nambu compartido para un par monopolo–antimonopolo en `p1`, `p2` a lo largo de `z`:
/// devuelve `(φ̂, h(r₁)·h(r₂))` con amortiguación radial `exp(-ρ² / sig2)` para evitar saltos en
/// las costuras periódicas x/y y perfil `tanh(r₁·inv_xi)·tanh(r₂·inv_xi)`.
pub(crate) fn nambu_monopole_pair_ansatz(
    p: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    sig2: f64,
    inv_xi: f64,
) -> ([f64; 3], f64) {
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
    let h = (n1 * inv_xi).tanh() * (n2 * inv_xi).tanh();
    (dir, h)
}

/// Símbolo de Levi-Civita ε_ijk.
#[inline(always)]
pub(super) fn levi(i: usize, j: usize, k: usize) -> f64 {
    match (i, j, k) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}
