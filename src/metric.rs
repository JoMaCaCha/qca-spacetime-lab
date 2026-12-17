//! Dirac en un espacio-tiempo conformemente plano (§2.15): con g = Ω²·η, la ecuación de Dirac sin
//! masa es invariante conforme y Dirac en g es Dirac plano con masa m·Ω(r). La caminata de Dirac 2D
//! con la masa por celda de §2.13 ya es ese espacio-tiempo curvo.
//! - Nordström en 2D: Ω = 1 + Φ. Una partícula en reposo cae con a = −∇Φ sin depender de m₀
//!   (principio de equivalencia), su frecuencia es m₀·(1 + Φ) (corrimiento al rojo), una partícula
//!   rápida pesa menos, −(m/E)²·∇Φ, y la luz no siente Φ. Es la gravedad escalar de Nordström,
//!   descartada por la observación (no desvía la luz).
//! - En 1+1D toda métrica es conformemente plana: la parte radial de Schwarzschild en coordenada
//!   tortuga, x* = r + 2M·ln(r/2M − 1), con Ω² = 1 − 2M/r(x*). Es solo la parte radial; Φ es un
//!   campo externo fijo y no se resuelven las ecuaciones de Einstein.

use crate::dirac2d::{dirac2d_matrix, su2_band};
use crate::util::min_image;
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

/// u = r/(2M) − 1 de la coordenada tortuga: x*/2M − 1 = u + ln u (sin cancelación cerca del horizonte).
pub fn tortoise_u(xs: f64, m: f64) -> f64 {
    if !(xs.is_finite() && m.is_finite()) || m <= 0.0 {
        return 0.0;
    }
    let cc = xs / (2.0 * m) - 1.0;
    if !cc.is_finite() {
        return if xs > 0.0 { xs / (2.0 * m) } else { 0.0 };
    }
    if cc < -700.0 {
        return 0.0;
    }
    let mut u = if cc > 1.0 { cc - cc.ln() } else { cc.exp().max(1e-300) };
    for _ in 0..100 {
        if !u.is_finite() || u <= 1e-300 {
            u = 1e-300;
            break;
        }
        let f = u + u.ln() - cc;
        // Forma sin desbordamiento de 1/u: u - f / (1 + 1/u) = u - u*f / (1 + u)
        let nu = u - u * f / (1.0 + u);
        u = if !nu.is_finite() || nu <= 0.0 { (0.5 * u).max(1e-300) } else { nu };
        if f.abs() < 1e-14 * cc.abs().max(1.0) {
            break;
        }
    }
    u
}

/// r(x*) de la coordenada tortuga: x*/2M − 1 = u + ln u con u = r/2M − 1 (Newton).
pub fn tortoise_r(xs: f64, m: f64) -> f64 {
    if !(xs.is_finite() && m.is_finite()) || m <= 0.0 {
        return 0.0;
    }
    let cc = xs / (2.0 * m) - 1.0;
    if !cc.is_finite() {
        return if xs > 0.0 { xs } else { 2.0 * m };
    }
    2.0 * m * (1.0 + tortoise_u(xs, m))
}

/// Ω = √(1 − 2M/r(x*)) = √(u / (1 + u)), estable hasta u ≈ 10⁻³⁰⁰ cerca del horizonte.
pub fn schwarzschild_omega(xs: f64, m: f64) -> f64 {
    if !(xs.is_finite() && m.is_finite()) || m <= 0.0 {
        return 0.0;
    }
    let u = tortoise_u(xs, m);
    if u.is_infinite() && u.is_sign_positive() {
        return 1.0;
    }
    if !u.is_finite() || u <= 0.0 {
        return 0.0;
    }
    (u / (1.0 + u)).sqrt()
}

impl QuantumSpacetimeUniverse {
    /// Ω(x, y) del potencial conforme actual.
    pub(crate) fn conformal_omega(&self, x: f64, y: f64) -> f64 {
        let (kind, a) = (self.conf.kind, self.conf.amp);
        match kind {
            1 => 1.0 + a * (2.0 * PI * x / self.w as f64).cos(),
            2 => {
                let dx = min_image(x - self.conf.pos[0], self.w as f64);
                let dy = min_image(y - self.conf.pos[1], self.h as f64);
                1.0 + a * (-(dx * dx + dy * dy) / (2.0 * self.conf.width * self.conf.width)).exp()
            }
            3 => schwarzschild_omega(x - self.conf.pos[0], a),
            _ => 1.0,
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.15 (escenario Dirac 2D): 0 = nada, 1 = pozo cos(2πx/W) (Φ = amplitude·cos), 2 = pozo
    /// gaussiano en (x, y) de anchura `width`, 3 = Schwarzschild radial en coordenada tortuga
    /// (amplitude = M, x = celda con x* = 0). La masa de Dirac pasa a ser m₀·Ω, con m₀ la masa actual.
    pub fn set_conformal_potential(&mut self, kind: u32, amplitude: f32, x: f32, y: f32, width: f32) {
        self.message.clear();
        if self.scenario != 2 || self.dim != 2 || self.sw.active || self.fl.active {
            self.set_message("El potencial conforme necesita el escenario Dirac 2D sin mezcla de sabores (§2.15).");
            return;
        }
        if !(amplitude.is_finite() && x.is_finite() && y.is_finite() && width.is_finite()) {
            return;
        }
        self.conf.kind = kind.min(3);
        self.conf.amp = if self.conf.kind == 3 { (amplitude as f64).max(0.5) } else { (amplitude as f64).clamp(-0.5, 0.5) };
        self.conf.pos = [x as f64, y as f64];
        self.conf.width = (width as f64).max(0.5);
        if self.conf.kind == 0 {
            self.clear_dirac_mass();
            return;
        }
        self.conf.m0 = self.mass as f64;
        let n = self.w * self.h;
        if self.dmass.m.len() != n || self.dmass.cs.len() != 2 * n {
            let (Some(m_buf), Some(cs_buf)) = (
                crate::util::try_alloc_vec(n, 0.0f32),
                crate::util::try_alloc_vec(2 * n, 0.0f32),
            ) else {
                self.conf.clear();
                self.dmass.active = false;
                self.set_message("Memoria insuficiente para asignar el potencial conforme.");
                return;
            };
            self.dmass.m = m_buf;
            self.dmass.cs = cs_buf;
        }
        for i in 0..n {
            let (px, py) = ((i % self.w) as f64, (i / self.w) as f64);
            self.dmass.m[i] = (self.conf.m0 * self.conformal_omega(px, py)) as f32;
        }
        self.dmass.active = true;
        self.dmass.yukawa = 0;
        self.dmass.phi = Vec::new();
        self.dmass.pi = Vec::new();
        self.dmass.src_buf = Vec::new();
        self.dmass_refresh();
    }

    /// Ω en una celda (1 sin potencial conforme).
    pub fn conformal_omega_at(&self, x: f32, y: f32) -> f64 {
        if !(x.is_finite() && y.is_finite()) {
            return 1.0;
        }
        self.conformal_omega(x as f64, y as f64)
    }

    /// r(x*) de la coordenada tortuga con masa M.
    pub fn tortoise_radius(&self, x_star: f32, m: f32) -> f64 {
        tortoise_r(x_star as f64, m as f64)
    }

    /// x*(r) = r + 2M·ln(r/2M − 1).
    pub fn tortoise_coordinate(&self, r: f32, m: f32) -> f64 {
        let (r, m) = (r as f64, m as f64);
        if !(r.is_finite() && m.is_finite()) || m <= 0.0 || r <= 2.0 * m {
            return f64::NAN;
        }
        r + 2.0 * m * (r / (2.0 * m) - 1.0).ln()
    }

    /// Geodésica radial soltada en reposo en x*₀ (Schwarzschild, kind = 3): x*(t) en `steps` pasos
    /// de la ecuación v̇ = −Ω·Ω′/Ω₀² (equivale a d(x*)/dt = −√(1 − Ω²/Ω₀²)), con RK4 de 8 subpasos.
    pub fn schwarzschild_geodesic(&self, x_star0: f32, m: f32, steps: u32) -> Vec<f64> {
        let m = m as f64;
        if !(x_star0.is_finite() && m.is_finite()) || m <= 0.0 {
            return Vec::new();
        }
        #[cfg(target_arch = "wasm32")]
        let steps = steps.min(20_000);
        #[cfg(not(target_arch = "wasm32"))]
        let steps = steps.min(200_000);
        let o0 = schwarzschild_omega(x_star0 as f64, m);
        if !o0.is_finite() || o0 <= 1e-15 {
            return vec![x_star0 as f64; steps as usize + 1];
        }
        let inv_o0_2 = 1.0 / (o0 * o0);
        // Analítica exacta sin cancelación: v̇ = −(M/r²)(1 − 2M/r)/Ω₀² = −u / (4M·(1+u)³·Ω₀²)
        let acc = |x: f64| {
            let u = tortoise_u(x, m);
            if !u.is_finite() || u <= 0.0 {
                0.0
            } else {
                let opu = 1.0 + u;
                -(u / (4.0 * m * opu * opu * opu)) * inv_o0_2
            }
        };
        let (mut x, mut v) = (x_star0 as f64, 0.0f64);
        let mut out = Vec::with_capacity(steps as usize + 1);
        out.push(x);
        let sub = 8;
        let dt = 1.0 / sub as f64;
        for _ in 0..steps {
            for _ in 0..sub {
                let (k1x, k1v) = (v, acc(x));
                let (k2x, k2v) = (v + 0.5 * dt * k1v, acc(x + 0.5 * dt * k1x));
                let (k3x, k3v) = (v + 0.5 * dt * k2v, acc(x + 0.5 * dt * k2x));
                let (k4x, k4v) = (v + dt * k3v, acc(x + dt * k3x));
                x += dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
                v += dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
            }
            out.push(x);
        }
        out
    }

    /// Dirac 2D: onda plana en y (k_y) con envolvente gaussiana en x de anchura σ y el espinor de
    /// la banda en (0, k_y) (§3.12: "una partícula rápida pesa menos").
    pub fn inject_dirac_plane_wave_y(&mut self, x: f32, sigma: f32, ky: f32, band: i32) {
        if self.scenario != 2 || self.dim != 2 || self.sw.active || self.fl.active {
            return;
        }
        if !(x.is_finite() && sigma.is_finite() && ky.is_finite()) || sigma <= 0.0 {
            return;
        }
        let (x0, s, ky) = (x as f64, (sigma as f64).max(0.5), ky as f64);
        let sp = su2_band(&dirac2d_matrix(self.mass as f64, 0.0, ky), if band < 0 { -1 } else { 1 }).1;
        let n = self.w * self.h;
        let nco = self.ncol.max(1);
        let stride = self.stride();
        if self.buffer_read.len() < n * stride {
            return;
        }
        let has_walls = self.has_walls && self.wall.len() >= n;
        let env_x: Vec<f64> = (0..self.w)
            .map(|px| {
                let dx = min_image(px as f64 - x0, self.w as f64);
                (-dx * dx / (2.0 * s * s)).exp()
            })
            .collect();
        let phase_y: Vec<crate::dirac2d::C64> = (0..self.h)
            .map(|py| crate::dirac2d::C64::from_polar(1.0, ky * py as f64))
            .collect();
        let mut norm = 0.0f64;
        for py in 0..self.h {
            let row = py * self.w;
            for (px, &e) in env_x.iter().enumerate() {
                if has_walls && self.wall[row + px] != 0 {
                    continue;
                }
                norm += e * e;
            }
        }
        if !norm.is_finite() || norm <= 0.0 {
            return;
        }
        let a = 1.0 / norm.sqrt();
        for (py, &ph) in phase_y.iter().enumerate() {
            let row = py * self.w;
            for (px, &e) in env_x.iter().enumerate() {
                let i = row + px;
                if has_walls && self.wall[i] != 0 {
                    continue;
                }
                let val = ph * (e * a);
                for (comp, &sp_c) in sp.iter().enumerate() {
                    let v = val * sp_c;
                    let o = i * stride + 2 * (comp * nco);
                    self.buffer_read[o] += v.re as f32;
                    self.buffer_read[o + 1] += v.im as f32;
                }
            }
        }
    }

    /// Prioridad 2 (Sección 6.1 y Sección 10 de Aharonov y Elitzur, arXiv:2611.12971):
    /// interferometría de relojes de Zych + testigo de gravedad cuántica (potencial conforme
    /// superpuesto Ω₁, Ω₂) frente a gravedad semiclásica de campo medio (Ω̄ = (Ω₁+Ω₂)/2).
    #[cfg(feature = "research-batch")]
    pub fn clock_interferometry_witness(&self, phi_diff: f32, tau_0: f32, t_run: f32) -> Vec<f64> {
        let pd = crate::util::clamp_finite(phi_diff as f64, 1e-4, 0.25, 0.04);
        let t0 = crate::util::clamp_finite(tau_0 as f64, 0.02, 2.0, 0.25);
        let tr = crate::util::clamp_finite(t_run as f64, 0.01, 2.0, 0.05);
        run_clock_interferometry_witness(pd, t0, tr)
    }
}

/// Interferometría de relojes conformes de Zych y contraste gravedad cuántica vs. campo medio
/// semiclásico (Secciones 6.1 y 10 de Aharonov y Elitzur, arXiv:2611.12971):
/// 1) Evalúa dos capas de Schwarzschild (`Ω₁ = √(1 − 2M/r₁)`, `Ω₂ = √(1 − 2M/r₂)`) con diferencia
///    relativa de tasa de reloj `Ω₂ − Ω₁ ≈ phi_diff`, y compara la evolución de un reloj de Dirac
///    en reposo (`dirac2d_matrix(m₀·Ω, 0, 0)`) frente a la predicción analítica `m₀ (Ω₂ − Ω₁) t`.
/// 2) Acopla el reloj a un sistema de decaimiento de ancho de banda finito (Ec. 17) y compara:
///    - Superposición cuántica de potenciales (capa cuántica): visibilidad de Zych `V_Q < 1` y
///      testigo post-seleccionado `p_exc^Q(f) > |A(τ_0)|²` dentro del tiempo de memoria `τ_c`.
///    - Gravedad semiclásica de campo medio (Rosenfeld / Newton–Schrödinger como en `gravity.rs`):
///      un único potencial medio `Ω̄` ⇒ `V_MF = 1`, `δ_MF = 0` y ningún testigo de reversión posible.
///
/// Devuelve 12 valores:
/// `[omega_1, omega_2, delta_clock, vis_quantum, vis_mean_field, dirac_phase_diff_sim,
///   dirac_phase_diff_pred, p_exc_inserted, p_exc_quantum_post, p_exc_mean_field,
///   pf_shell_opt, shell_table_delta_ton_1m]`.
#[cfg(feature = "research-batch")]
pub fn run_clock_interferometry_witness(phi_diff: f64, tau_0: f64, t_run: f64) -> Vec<f64> {
    let pd = crate::util::clamp_finite(phi_diff, 1e-4, 0.25, 0.04);
    let t0 = crate::util::clamp_finite(tau_0, 0.02, 2.0, 0.25);
    let tr = crate::util::clamp_finite(t_run, 0.01, 2.0, 0.05);

    // Dos interiores planos de capas de Schwarzschild (Birkhoff, Ec. 18 de arXiv:2611.12971):
    // elegimos M = 1, r₂ grande (x*₂ = 200) y r₁ tal que Ω₂ − Ω₁ = pd
    let m_bh = 1.0f64;
    let omega_2 = schwarzschild_omega(200.0, m_bh);
    let omega_1 = (omega_2 - pd).clamp(0.1, omega_2 - 1e-5);
    let alpha_bar = 0.5 * (omega_1 + omega_2);
    let delta_clock = 0.5 * (omega_2 - omega_1);

    // Verificación directa del reloj de Dirac en reposo (k = 0) en la caminata 2D de `dirac2d.rs`:
    // cada paso aplica U = exp(−i m_eff σ_x) ⇒ en el autoestado superior la fase avanza −m_eff por paso.
    let m0 = 0.20f64;
    let steps_dirac = 100usize;
    let evolve_dirac_clock_phase = |omega: f64| -> f64 {
        let u = dirac2d_matrix(m0 * omega, 0.0, 0.0);
        let (_, vec0) = su2_band(&u, 1);
        let mut psi = vec0;
        let mut phase = 0.0f64;
        for _ in 0..steps_dirac {
            let next = [
                u[0][0] * psi[0] + u[0][1] * psi[1],
                u[1][0] * psi[0] + u[1][1] * psi[1],
            ];
            let overlap = psi[0].conj() * next[0] + psi[1].conj() * next[1];
            phase -= overlap.arg();
            psi = next;
        }
        phase
    };
    let phase_1 = evolve_dirac_clock_phase(omega_1);
    let phase_2 = evolve_dirac_clock_phase(omega_2);
    let dirac_phase_diff_sim = phase_2 - phase_1;
    let dirac_phase_diff_pred = m0 * (omega_2 - omega_1) * steps_dirac as f64;

    // Sistema de decaimiento con memoria finita (Γ = 0,2, Λ = 2,0 ⇒ τ_c = 0,5 > τ_0 = 0,25)
    let gamma = 0.20f64;
    let lambda = 2.0f64;
    let a_ins = crate::open_quantum::lorentz_cutoff_survival(t0, gamma, lambda);
    let p_exc_inserted = a_ins * a_ins;

    // Visibilidad de Zych (Sección 6.1): V = |A(2 δ t)|
    // Para medir una caída de visibilidad apreciable en el reloj interferométrico usamos t_vis = 20·tr
    let vis_quantum = crate::open_quantum::lorentz_cutoff_survival(2.0 * delta_clock * (20.0 * tr), gamma, lambda).abs();
    let vis_mean_field = 1.0f64;

    // Rama cuántica (capa en superposición): post-selección α_w t = −τ_0
    let alpha_w = -t0 / tr;
    let (p_exc_quantum_post, _, pf_shell_opt) =
        crate::open_quantum::two_branch_lorentz_p_exc(t0, tr, alpha_bar, delta_clock, alpha_w, gamma, lambda, 1.0);

    // Control de gravedad semiclásica de campo medio (Rosenfeld / Newton–Schrödinger):
    // un potencial clásico medio Ω̄ único ⇒ evolución puramente hacia delante durante Ω̄·t
    let a_mf = crate::open_quantum::lorentz_cutoff_survival(t0 + alpha_bar * tr, gamma, lambda);
    let p_exc_mean_field = a_mf * a_mf;

    // Valor de referencia físico de la Tabla 1 (capas de 1 tonelada a R₁ = 1 m y R₂ = 2 m):
    // ΔΩ = G M / c² · (1/R₁ − 1/R₂) ≈ 3,71 × 10⁻²⁵ ⇒ semidiferencia δ = ½ ΔΩ ≈ 1,86 × 10⁻²⁵
    // (o δ ≈ 3,71 × 10⁻²⁵ si R₂ → ∞).
    let g_newton = 6.674_30e-11f64;
    let c_light = 299_792_458.0f64;
    let m_ton = 1000.0f64;
    let (r1, r2) = (1.0f64, 2.0f64);
    let shell_table_delta = 0.5 * (g_newton * m_ton / (c_light * c_light)) * (1.0 / r1 - 1.0 / r2);

    vec![
        omega_1,
        omega_2,
        delta_clock,
        vis_quantum,
        vis_mean_field,
        dirac_phase_diff_sim,
        dirac_phase_diff_pred,
        p_exc_inserted,
        p_exc_quantum_post,
        p_exc_mean_field,
        pf_shell_opt,
        shell_table_delta,
    ]
}
