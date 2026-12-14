//! Fase 16 — Fenomenología de redes 3D no cúbicas (BCC, FCC, isotrópica SC+FCC), motor de
//! verosimilitud estadística sobre catálogos astrofísicos reales (GRB, Kislat–Krawczynski,
//! IceCube/KM3NeT) y fermiones quirales de frontera finita (Kaplan y Sen, PRL 132, 141604, 2024;
//! Golterman y Shamir, 2025) + escáner QCA de 4 componentes.

pub(crate) use crate::linalg::hermitian_eig;
use crate::linalg::random_rotation_so3;
use crate::rng::SplitMix64;
use crate::util::{clamp_finite, fibonacci_sphere, par_map};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

type C = Complex<f64>;

use crate::util::E_PLANCK_GEV as E_PLANCK;

// ------------------------------------------------------------------ 1. Redes 3D no cúbicas (SC, BCC, FCC, isotrópica SC+FCC)

/// Evalúa la relación de dispersión y su anisotropía direccional A₂(n̂) en 600 direcciones de
/// Fibonacci para cinco clases de redes 3D:
///   0: Cúbica simple (SC) orden fijo (n = 1, birrefringente)
///   1: Cúbica simple (SC) palindrómica (n = 2, anisotropía ~ I₄ = n_x⁴ + n_y⁴ + n_z⁴)
///   2: BCC (cúbica centrada en el cuerpo, 4 diagonales (±1,±1,±1)) palindrómica (n = 2)
///   3: FCC (cúbica centrada en caras, 6 pares de diagonales de cara) palindrómica (n = 2)
///   4: Esténcil isotrópico palindrómico SC+FCC (⅓ SC + ⅔ FCC: cancela exactamente I₄ en O(k²Δx²)!)
///   5: BCC de orden fijo (comprueba si BCC sin palíndromo también tiene asimetría CPT-impar n = 1)
pub fn run_noncubic_lattice_lv_map() -> Vec<f64> {
    let ndirs = 400usize;
    let dirs = fibonacci_sphere(ndirs);

    // Funciones de dispersión sin masa ω(k) = √(2 F(k)) para cada red palindrómica (con F(k) = k²/2 + O(k⁴))
    // y el producto de ejes para SC / BCC de orden fijo.
    let omega_sc_fixed = |k: [f64; 3]| -> f64 {
        crate::util::acos_sc_fixed(k[0], k[1], k[2])
    };
    let omega_sc_pal = |k: [f64; 3]| -> f64 {
        let f = (1.0 - k[0].cos()) + (1.0 - k[1].cos()) + (1.0 - k[2].cos());
        (2.0 * f).max(0.0).sqrt()
    };
    let omega_bcc_pal = |k: [f64; 3]| -> f64 {
        // 4 diagonales (±1,±1,±1): F_BCC = 1 − cos kx cos ky cos kz = k²/2 − (3k⁴ − 2Σk_a⁴)/24
        let f = 1.0 - k[0].cos() * k[1].cos() * k[2].cos();
        (2.0 * f).max(0.0).sqrt()
    };
    let omega_fcc_pal = |k: [f64; 3]| -> f64 {
        // 6 pares (±1,±1,0): F_FCC = ½ Σ_{a<b}(1 − cos k_a cos k_b) = k²/2 − (3k⁴ − Σk_a⁴)/48
        let (cx, cy, cz) = (k[0].cos(), k[1].cos(), k[2].cos());
        let f = 0.5 * ((1.0 - cx * cy) + (1.0 - cy * cz) + (1.0 - cz * cx));
        (2.0 * f).max(0.0).sqrt()
    };
    let omega_iso_sc_fcc = |k: [f64; 3]| -> f64 {
        // Combinación isotrópica exacta: ⅓ F_SC + ⅔ F_FCC cancela Σ k_a⁴ exactamente a O(k⁴)!
        let (cx, cy, cz) = (k[0].cos(), k[1].cos(), k[2].cos());
        let f_sc = (1.0 - cx) + (1.0 - cy) + (1.0 - cz);
        let f_fcc = 0.5 * ((1.0 - cx * cy) + (1.0 - cy * cz) + (1.0 - cz * cx));
        let f = (f_sc + 2.0 * f_fcc) / 3.0;
        (2.0 * f).max(0.0).sqrt()
    };
    // Caminata unitaria BCC de orden fijo en SU(2): producto de 4 saltos a lo largo de d_m = (±1,±1,±1)/√3
    let omega_bcc_fixed = |k: [f64; 3]| -> f64 {
        let s3 = 1.0 / 3.0f64.sqrt();
        let axes = [
            [s3, s3, s3],
            [s3, -s3, -s3],
            [-s3, s3, -s3],
            [-s3, -s3, s3],
        ];
        // Multiplicamos cuaterniones unitarios q_m = (cos(θ_m), −sin(θ_m) d_m) con θ_m = (√3/4)(k·d_m)
        // Nota: Σ_m (d_m ⊗ d_m) = (4/3) I ⇒ con ángulo θ_m = (3/4)(k·d_m) el límite k→0 da ω = |k| exacto!
        let mut q = [1.0, 0.0, 0.0, 0.0];
        for ax in axes {
            let kd = k[0] * ax[0] + k[1] * ax[1] + k[2] * ax[2];
            let th = 0.75 * kd;
            let (st, ct) = th.sin_cos();
            let qm = [ct, -st * ax[0], -st * ax[1], -st * ax[2]];
            q = [
                q[0] * qm[0] - q[1] * qm[1] - q[2] * qm[2] - q[3] * qm[3],
                q[0] * qm[1] + q[1] * qm[0] + q[2] * qm[3] - q[3] * qm[2],
                q[0] * qm[2] - q[1] * qm[3] + q[2] * qm[0] + q[3] * qm[1],
                q[0] * qm[3] + q[1] * qm[2] - q[2] * qm[1] + q[3] * qm[0],
            ];
        }
        crate::util::acos_quat(q)
    };

    // Mide el coeficiente A₂(n̂) = (ω(k n̂)/k − 1) / k² en k = 0,04 y su dispersión direccional (max − min)
    // además de la asimetría CPT-impar |ω(k) − ω(−k)| en k = (0,18; 0,13; 0,09).
    let measure_aniso = |f: &dyn Fn([f64; 3]) -> f64| -> (f64, f64, f64, f64) {
        let kt = [0.18, 0.13, 0.09];
        let asym = (f(kt) - f([-kt[0], -kt[1], -kt[2]])).abs();
        let k0 = 0.04;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        let mut sum = 0.0;
        let mut sum2 = 0.0;
        for &d in &dirs {
            let om = f([k0 * d[0], k0 * d[1], k0 * d[2]]);
            let a2 = (om / k0 - 1.0) / (k0 * k0);
            mn = mn.min(a2);
            mx = mx.max(a2);
            sum += a2;
            sum2 += a2 * a2;
        }
        let mean = sum / ndirs as f64;
        let std = (sum2 / ndirs as f64 - mean * mean).max(0.0).sqrt();
        (asym, mean, mx - mn, std)
    };

    let r_sc_fix = measure_aniso(&omega_sc_fixed);
    let r_sc_pal = measure_aniso(&omega_sc_pal);
    let r_bcc_pal = measure_aniso(&omega_bcc_pal);
    let r_fcc_pal = measure_aniso(&omega_fcc_pal);
    let r_iso = measure_aniso(&omega_iso_sc_fcc);
    let r_bcc_fix = measure_aniso(&omega_bcc_fixed);

    // También comprobamos la anisotropía en O(k⁴) del esténcil SC+FCC (en k = 0,12):
    let mut mn4 = f64::INFINITY;
    let mut mx4 = f64::NEG_INFINITY;
    for &d in &dirs {
        let k1 = 0.04;
        let k2 = 0.12;
        let a2_1 = (omega_iso_sc_fcc([k1 * d[0], k1 * d[1], k1 * d[2]]) / k1 - 1.0) / (k1 * k1);
        let a2_2 = (omega_iso_sc_fcc([k2 * d[0], k2 * d[1], k2 * d[2]]) / k2 - 1.0) / (k2 * k2);
        let a4 = (a2_2 - a2_1) / (k2 * k2 - k1 * k1);
        mn4 = mn4.min(a4);
        mx4 = mx4.max(a4);
    }

    // [asym_sc_fix, spread_sc_pal, spread_bcc_pal, spread_fcc_pal, spread_iso_sc_fcc, asym_bcc_fix, mean_sc, mean_bcc, mean_fcc, mean_iso, spread_a4_iso]
    vec![
        r_sc_fix.0,
        r_sc_pal.2,
        r_bcc_pal.2,
        r_fcc_pal.2,
        r_iso.2,
        r_bcc_fix.0,
        r_sc_pal.1,
        r_bcc_pal.1,
        r_fcc_pal.1,
        r_iso.1,
        mx4 - mn4,
    ]
}

// ------------------------------------------------------------------ 2. Cosmología FLRW enchufable (ΛCDM, CPL, QCD-DE; Lee et al. ApJ 2026) y verosimilitud estadística
// Reutiliza las 16 cotas al 95 % de Kislat y Krawczynski (PRD 95, 083013, 2017, tabla IV) definidas en `crate::planck::KK_LIMITS`.

/// Velocidad de la luz en km/s para distancias cosmológicas D_H = c/H(z) y D_M en Mpc.
const C_KM_S: f64 = 299_792.458;
/// Factor exacto de conversión de (km/s/Mpc)⁻¹ a segundos: 1 Mpc / (1 km/s) = 3,085677581491367e19 s.
const MPC_PER_KM_S_IN_SEC: f64 = 3.085_677_581_491_367e19;

/// Fondo cosmológico FLRW plano enchufable para integrales de distancia LIV (Jacob–Piran),
/// cocientes BAO y escenarios de expansión:
/// - `Lcdm`: constante cosmológica estándar w = −1.
/// - `W0WaCdm`: parametrización CPL w(a) = w₀ + w_a (1 − a) (Chevallier–Polarski–Linder).
/// - `QcdDe`: energía oscura topológica de vacío QCD sin campos propagantes
///   (Lee, van de Bruck, Di Valentino, Van Waerbeke y Zhitnitsky, ApJ 1012, 172, 2026 / arXiv:2606.20036).
#[derive(Clone, Copy, Debug)]
pub enum FlrwModel {
    Lcdm {
        h0: f64,
        omega_m: f64,
        omega_r: f64,
    },
    W0WaCdm {
        h0: f64,
        omega_m: f64,
        omega_r: f64,
        w0: f64,
        wa: f64,
    },
    QcdDe {
        h0: f64,
        omega_m: f64,
        omega_r: f64,
        z_q: f64,
        dz_q: f64,
    },
}

impl FlrwModel {
    /// Parámetros de referencia Planck 2018 usados históricamente en `cosmic_k_n` (Ω_r = 0).
    pub const fn planck_lcdm() -> Self {
        FlrwModel::Lcdm { h0: 67.4, omega_m: 0.315, omega_r: 0.0 }
    }

    /// Parámetros ΛCDM de referencia para `CMB-SPA+DD+DESI` (Tabla 2 de Lee et al. 2026).
    pub const fn desi_lcdm() -> Self {
        FlrwModel::Lcdm { h0: 68.14, omega_m: 0.3049, omega_r: 9.0e-5 }
    }

    /// Parámetros CPL de referencia (Fig. 2/6 de Lee et al. 2026; cruce fantasma en z ~ 0,35).
    pub const fn desi_w0wa() -> Self {
        FlrwModel::W0WaCdm { h0: 67.49, omega_m: 0.3132, omega_r: 9.0e-5, w0: -0.77, wa: -0.88 }
    }

    /// Parámetros QCD-DE ajustados a `CMB-SPA+DD+DESI` (Tablas 2–3 de Lee et al. 2026:
    /// H₀ = 67,74, Ω_m = 0,3109, z_q = 0,68, Δz_q = 0,82).
    pub const fn lee2026_qcd_de() -> Self {
        FlrwModel::QcdDe { h0: 67.74, omega_m: 0.3109, omega_r: 9.0e-5, z_q: 0.68, dz_q: 0.82 }
    }

    /// Constante de Hubble actual H₀ en km/s/Mpc.
    pub fn h0(&self) -> f64 {
        match *self {
            FlrwModel::Lcdm { h0, .. }
            | FlrwModel::W0WaCdm { h0, .. }
            | FlrwModel::QcdDe { h0, .. } => h0,
        }
    }

    /// Función de conmutación adiabática β(z), derivada a·dβ/d(ln a) y normalización A_q
    /// (Ecs. 22–23 de arXiv:2606.20036). Devuelve `(1, 0, 1)` para modelos no QCD-DE.
    pub fn qcd_beta_and_deriv(&self, z: f64) -> (f64, f64, f64) {
        let FlrwModel::QcdDe { z_q, dz_q, .. } = *self else {
            return (1.0, 0.0, 1.0);
        };
        let dz = dz_q.max(1e-6);
        let arg_ds = (-(1.0 + z_q) / dz).clamp(-500.0, 500.0);
        let a_q = 1.0 + arg_ds.exp();
        let arg = ((z - z_q) / dz).clamp(-500.0, 500.0);
        let beta = a_q / (1.0 + arg.exp());
        let a_dbeta_dlna = beta * (a_q - beta) / (a_q * dz);
        (beta, a_dbeta_dlna, a_q)
    }

    /// Constante de Hubble asintótica de de Sitter H̄ en km/s/Mpc (Ec. 9 y §2.5 de arXiv:2606.20036).
    /// Para QCD-DE se fija mediante la ligadura plana ΣΩ_i = 1 en z = 0: H̄ = H₀ (1 − Ω_m − Ω_r) / β(0).
    pub fn h_bar_km_s_mpc(&self) -> f64 {
        match *self {
            FlrwModel::Lcdm { h0, omega_m, omega_r } => h0 * (1.0 - omega_m - omega_r).max(0.0).sqrt(),
            FlrwModel::W0WaCdm { h0, omega_m, omega_r, .. } => h0 * (1.0 - omega_m - omega_r).max(0.0).sqrt(),
            FlrwModel::QcdDe { h0, omega_m, omega_r, .. } => {
                let (beta0, _, _) = self.qcd_beta_and_deriv(0.0);
                h0 * (1.0 - omega_m - omega_r).max(0.0) / beta0.max(1e-12)
            }
        }
    }

    /// Parámetro de Hubble H(z) en km/s/Mpc (Ec. 17 para QCD-DE; válido para z > −1).
    pub fn hubble_km_s_mpc(&self, z: f64) -> f64 {
        if !z.is_finite() || z <= -1.0 {
            return if z <= -1.0 { self.h_bar_km_s_mpc() } else { f64::NAN };
        }
        let opz = 1.0 + z;
        match *self {
            FlrwModel::Lcdm { h0, omega_m, omega_r } => {
                let ode = (1.0 - omega_m - omega_r).max(0.0);
                h0 * (omega_m * opz.powi(3) + omega_r * opz.powi(4) + ode).max(0.0).sqrt()
            }
            FlrwModel::W0WaCdm { h0, omega_m, omega_r, w0, wa } => {
                let ode = (1.0 - omega_m - omega_r).max(0.0);
                let f_de = opz.powf(3.0 * (1.0 + w0 + wa)) * (-3.0 * wa * z / opz).exp();
                h0 * (omega_m * opz.powi(3) + omega_r * opz.powi(4) + ode * f_de).max(0.0).sqrt()
            }
            FlrwModel::QcdDe { h0, omega_m, omega_r, .. } => {
                let h_bar = self.h_bar_km_s_mpc();
                let (beta, _, _) = self.qcd_beta_and_deriv(z);
                let half = 0.5 * h_bar * beta;
                let rho_term = h0 * h0 * (omega_m * opz.powi(3) + omega_r * opz.powi(4));
                half + (half * half + rho_term).max(0.0).sqrt()
            }
        }
    }

    /// Factor de expansión adimensional E(z) = H(z)/H₀.
    #[inline]
    pub fn e_of_z(&self, z: f64) -> f64 {
        self.hubble_km_s_mpc(z) / self.h0().max(1e-12)
    }

    /// Derivada temporal Ḣ(z) en (km/s/Mpc)² (Ec. 20 exacta para QCD-DE).
    pub fn h_dot_km_s_mpc2(&self, z: f64) -> f64 {
        if !z.is_finite() || z <= -1.0 {
            return 0.0;
        }
        let opz = 1.0 + z;
        let h = self.hubble_km_s_mpc(z);
        match *self {
            FlrwModel::Lcdm { h0, omega_m, omega_r } => {
                -0.5 * h0 * h0 * (3.0 * omega_m * opz.powi(3) + 4.0 * omega_r * opz.powi(4))
            }
            FlrwModel::W0WaCdm { h0, omega_m, omega_r, w0, wa } => {
                let ode = (1.0 - omega_m - omega_r).max(0.0);
                let w_de = w0 + wa * z / opz;
                let f_de = opz.powf(3.0 * (1.0 + w0 + wa)) * (-3.0 * wa * z / opz).exp();
                -0.5 * h0 * h0
                    * (3.0 * omega_m * opz.powi(3) + 4.0 * omega_r * opz.powi(4) + 3.0 * (1.0 + w_de) * ode * f_de)
            }
            FlrwModel::QcdDe { h0, omega_m, omega_r, .. } => {
                let h_bar = self.h_bar_km_s_mpc();
                let (beta, a_dbeta_dlna, _) = self.qcd_beta_and_deriv(z);
                let dbeta_dlna = opz * a_dbeta_dlna;
                let denom = (2.0 * h * h - h_bar * h * beta).max(1e-30);
                let stress = h0 * h0 * (3.0 * omega_m * opz.powi(3) + 4.0 * omega_r * opz.powi(4));
                (h * h / denom) * (h_bar * h * dbeta_dlna - stress)
            }
        }
    }

    /// Condición adiabática |Ḣ| / (H · H̄) (Ec. 13 y Fig. 2b de arXiv:2606.20036; ≪ 1 en régimen adiabático).
    pub fn adiabatic_ratio(&self, z: f64) -> f64 {
        let h = self.hubble_km_s_mpc(z);
        let h_bar = self.h_bar_km_s_mpc();
        let h_dot = self.h_dot_km_s_mpc2(z);
        h_dot.abs() / (h * h_bar).max(1e-30)
    }

    /// Ecuación de estado efectiva de energía oscura w_DE(z) = P_DE / ρ_DE (Ecs. 18–20).
    pub fn w_de(&self, z: f64) -> f64 {
        if !z.is_finite() || z <= -1.0 {
            return -1.0;
        }
        let opz = 1.0 + z;
        match *self {
            FlrwModel::Lcdm { .. } => -1.0,
            FlrwModel::W0WaCdm { w0, wa, .. } => w0 + wa * z / opz,
            FlrwModel::QcdDe { h0, omega_r, .. } => {
                let h = self.hubble_km_s_mpc(z);
                let h_bar = self.h_bar_km_s_mpc();
                let (beta, _, _) = self.qcd_beta_and_deriv(z);
                let h_dot = self.h_dot_km_s_mpc2(z);
                let denom = 3.0 * h_bar * h * beta;
                if denom <= 1e-30 {
                    return -1.0;
                }
                let p_rad_8pig = h0 * h0 * omega_r * opz.powi(4);
                (-(2.0 * h_dot + 3.0 * h * h) - p_rad_8pig) / denom
            }
        }
    }

    /// Encuentra el corrimiento al rojo z_phantom ∈ (0, 3) donde w_DE(z) cruza −1 (bisección exacta).
    pub fn find_phantom_crossing_z(&self) -> f64 {
        let mut lo = 0.0f64;
        let mut f_lo = self.w_de(lo) + 1.0;
        for step in 1..=300 {
            let hi = 3.0 * step as f64 / 300.0;
            let f_hi = self.w_de(hi) + 1.0;
            if f_lo * f_hi <= 0.0 {
                let mut a = lo;
                let mut b = hi;
                let mut fa = f_lo;
                for _ in 0..60 {
                    let mid = 0.5 * (a + b);
                    let fm = self.w_de(mid) + 1.0;
                    if fa * fm <= 0.0 {
                        b = mid;
                    } else {
                        a = mid;
                        fa = fm;
                    }
                }
                return 0.5 * (a + b);
            }
            lo = hi;
            f_lo = f_hi;
        }
        f64::NAN
    }

    /// Distancia comóvil transversal D_M(z) = ∫_0^z c/H(z') dz' en Mpc (universo plano, punto medio 400 pasos).
    pub fn comoving_distance_mpc(&self, z: f64) -> f64 {
        if !z.is_finite() || z <= 0.0 {
            return 0.0;
        }
        let steps = 400usize;
        let dz = z / steps as f64;
        let mut sum = 0.0;
        for i in 0..steps {
            let zp = (i as f64 + 0.5) * dz;
            sum += C_KM_S / self.hubble_km_s_mpc(zp);
        }
        sum * dz
    }

    /// Tres indicadores de distancia BAO (Ec. 31 de arXiv:2606.20036) en Mpc: `(D_M, D_H, D_V)`.
    pub fn bao_distances_mpc(&self, z: f64) -> (f64, f64, f64) {
        let dm = self.comoving_distance_mpc(z);
        let dh = C_KM_S / self.hubble_km_s_mpc(z);
        let dv = (z.max(0.0) * dm * dm * dh).cbrt();
        (dm, dh, dv)
    }

    /// Integral cosmológica de distancia de Jacob–Piran (2008) K_n(z) en segundos:
    ///   K_n(z) = ((1 + n) / (2 H₀)) ∫_0^z (1 + z')^n / E(z') dz'.
    pub fn jacob_piran_k_n(&self, z: f64, n: i32) -> f64 {
        if !z.is_finite() || z <= 0.0 {
            return 0.0;
        }
        let inv_h0 = MPC_PER_KM_S_IN_SEC / self.h0().max(1e-12);
        let steps = 400usize;
        let dz = z / steps as f64;
        let mut sum = 0.0;
        for i in 0..steps {
            let zp = (i as f64 + 0.5) * dz;
            sum += (1.0 + zp).powi(n) / self.e_of_z(zp);
        }
        0.5 * (1 + n) as f64 * inv_h0 * sum * dz
    }
}

/// Integral cosmológica de distancia de Jacob–Piran (2008) K_n(z) en segundos (Planck 2018 ΛCDM,
/// preservando compatibilidad exacta con la Vía A histórica).
fn cosmic_k_n(z: f64, n: i32) -> f64 {
    FlrwModel::planck_lcdm().jacob_piran_k_n(z, n)
}

/// Proyección analítica exacta sobre los armónicos esféricos Y_{3,m} (m = 0..3) del campo puro j = 3
/// f(s) = −½ (R^T s)_x (R^T s)_y (R^T s)_z = −½ (u·s)(v·s)(w·s), donde u, v, w son las columnas
/// ortonormales de R ∈ SO(3):
///   k_{3,m}(R) = ∫_{S²} Y_{3,m}^*(s) f(s) dΩ = −(4π/35) Ỹ_{3,m}^*(u, v, w),
/// obtenida por polarización exacta de tensores armónicos de rango 3 (exacta a precisión de máquina).
fn exact_k3_from_rot(rot: &[[f64; 3]; 3]) -> [C; 4] {
    let um = C::new(rot[0][0], -rot[1][0]);
    let uz = rot[2][0];
    let vm = C::new(rot[0][1], -rot[1][1]);
    let vz = rot[2][1];
    let wm = C::new(rot[0][2], -rot[1][2]);
    let wz = rot[2][2];
    let c0 = -(PI / 7.0).sqrt();
    let c1 = (PI / 84.0).sqrt();
    let c2 = -(PI / 210.0).sqrt();
    let c3 = (PI / 140.0).sqrt();
    [
        C::new(c0 * uz * vz * wz, 0.0),
        (um * (vz * wz) + vm * (wz * uz) + wm * (uz * vz)) * c1,
        (um * vm * wz + vm * wm * uz + wm * um * vz) * c2,
        (um * vm * wm) * c3,
    ]
}

/// Motor de verosimilitud estadística sobre catálogos astrofísicos reales:
/// 1) Catálogo de 3 GRB (GRB 090510 Fermi-LAT, GRB 190114C MAGIC, GRB 221009A LHAASO) con
///    integrales cosmológicas exactas K₁(z), K₂(z).
/// 2) Perfil χ²(Δx/ℓ_P) minimizado sobre `norients` orientaciones SO(3) usando los 16 coeficientes
///    de polarimetría óptica de Kislat y Krawczynski (PRD 95, 083013, 2017, Tabla IV), dando las
///    cotas exactas al 95 % CL (Δχ² = 3,84) y 5σ (Δχ² = 25,0) para el fotón de Mlodinow–Brun.
/// 3) Catálogo de neutrinos UHE (IceCube 1,04 / 2,0 / 6,05 PeV + KM3NeT 220 PeV, cota inferior al
///    90 % CL = 110 PeV) con cota conservadora de Cohen–Glashow para Weyl de orden fijo.
pub fn run_real_catalog_lv_likelihood(norients: usize) -> Vec<f64> {
    let n_or = norients.clamp(200, 3000);
    // 1. Integrales cosmológicas K_1(z) y K_2(z) para GRB 090510, GRB 190114C y GRB 221009A
    let k1_090510 = cosmic_k_n(0.903, 1);
    let k1_190114c = cosmic_k_n(0.4245, 1);
    let k1_221009a = cosmic_k_n(0.151, 1);
    let k2_221009a = cosmic_k_n(0.151, 2);

    // 2. Perfil χ²(Δx/ℓ_P) de polarimetría óptica (72 fuentes, Kislat & Krawczynski 2017):
    //    Para Mlodinow–Brun, A₁(n̂) = −n_x n_y n_z ⇒ Σ Y_jm k_jm = −½ n_x n_y n_z Δx.
    //    En cada orientación R ∈ SO(3), evaluamos k_{3,m}(R) analíticamente sin cuadratura numérica
    //    y acumulamos S(R) = Σ_{a ∈ j=3} (c_a(R) / σ_a)² (en unidades de (Δx/ℓ_P)⁻²),
    //    de modo que χ²_perfil(x) = x² · min_R S(R) exactamente!
    // Extraemos las 7 entradas j = 3 de `crate::planck::KK_LIMITS` (1σ = lim_95 / 1,96)
    let j3_lims: Vec<(usize, bool, f64)> = crate::planck::KK_LIMITS
        .iter()
        .filter(|&&(j, _, _, _)| j == 3)
        .map(|&(_, m, re, lim)| (m, re, lim / 1.959964))
        .collect();

    let indices: Vec<usize> = (0..n_or).collect();
    let mut all_s: Vec<f64> = par_map(&indices, |&idx| {
        let mut rng = SplitMix64::new(0xC47A_1060u64 ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let rot = random_rotation_so3([rng.next_f64(), rng.next_f64(), rng.next_f64()]);
        let k3 = exact_k3_from_rot(&rot);
        // χ² por unidad de (Δx / ℓ_P)² = Σ ((|k_{3m}| / E_P) / σ_{3m})²
        let mut s_chi2 = 0.0;
        for &(m, re, sig) in &j3_lims {
            let val = (if re { k3[m].re } else { k3[m].im }) / E_PLANCK;
            let z_score = val / sig;
            s_chi2 += z_score * z_score;
        }
        s_chi2
    });

    all_s.sort_by(f64::total_cmp);
    let s_min = all_s.first().copied().unwrap_or(1e-30).max(1e-30);
    let s_med = all_s.get(all_s.len() / 2).copied().unwrap_or(1e-30).max(1e-30);

    // Cotas de exclusión de perfil χ² en la PEOR orientación de la red (conservadoras):
    //   95 % CL (1 dof, Δχ² = 3,8415) y 5σ (Δχ² = 25,0)
    let dx_95_worst = (3.8414588 / s_min).sqrt();
    let dx_5sig_worst = (25.0 / s_min).sqrt();
    let dx_95_med = (3.8414588 / s_med).sqrt();

    // 3. Catálogo de neutrinos UHE (Cohen–Glashow conservador usando el extremo inferior al 90 % CL
    //    de KM3-230213A: E_lo = 110 PeV = 1,1e8 GeV, frente al nominal 220 PeV y IceCube 6,05 PeV):
    let a1_nu = 2.0 / 105.0f64.sqrt();
    let me = 0.51099895e-3;
    let dx_nu_km3_cons = 4.0 * me * me * E_PLANCK / (a1_nu * (1.1e8f64).powi(3));
    let dx_nu_icecube = 4.0 * me * me * E_PLANCK / (a1_nu * (6.05e6f64).powi(3));

    // Curva de perfil χ²(log10(Δx/ℓ_P)) para graficar (log10 x ∈ [−7,5, −4,5])
    let n_grid = 25usize;
    let mut out = vec![
        dx_95_worst,
        dx_5sig_worst,
        dx_95_med,
        dx_nu_km3_cons,
        dx_nu_icecube,
        k1_090510,
        k1_190114c,
        k1_221009a,
        k2_221009a,
        n_grid as f64,
    ];
    for i in 0..n_grid {
        let log_x = -7.5 + 3.0 * i as f64 / (n_grid - 1) as f64;
        let x = 10.0f64.powf(log_x);
        let chi2_worst = s_min * x * x;
        let chi2_med = s_med * x * x;
        out.push(log_x);
        out.push(chi2_worst.min(200.0));
        out.push(chi2_med.min(200.0));
    }
    out
}

// ------------------------------------------------------------------ 3. Kaplan–Sen (2024) frontera finita 4+1D y QCA de 4 componentes

/// Resultado consolidado de los dos modos Weyl de frontera (izquierdo en `s=0`, derecho en `s=L-1`)
/// en una losa abierta de Kaplan–Sen de grosor `L`.
pub(crate) struct KaplanSenEdgeInfo {
    pub omega_left: f64,
    pub chi_left: f64,
    pub chi_right: f64,
    pub prof_left: Vec<f64>,
    pub prof_right: Vec<f64>,
}

/// Construye y diagonaliza el Hamiltoniano de losa abierta de Kaplan–Sen (`dim = 4·l`)
/// para momento 3D `k` y vector cinético `s_vec` (cúbico estándar o isótropo mejorado).
pub(crate) fn kaplan_sen_slab_eig(l: usize, m_bulk: f64, k: [f64; 3], s_vec: [f64; 3]) -> (Vec<f64>, Vec<C>) {
    let dim = 4 * l;
    let mut h = vec![C::new(0.0, 0.0); dim * dim];
    let m0 = (1.0 - m_bulk) + (1.0 - k[0].cos()) + (1.0 - k[1].cos()) + (1.0 - k[2].cos());
    let (sx, sy, sz) = (s_vec[0], s_vec[1], s_vec[2]);
    // σ·s (2×2): [[sz, sx - i sy], [sx + i sy, -sz]]
    let s2 = [
        [C::new(sz, 0.0), C::new(sx, -sy)],
        [C::new(sx, sy), C::new(-sz, 0.0)],
    ];
    for s in 0..l {
        let b = 4 * s;
        // Bloque τ_z ⊗ (σ·s): +s2 en (0..2), −s2 en (2..4)
        for r in 0..2 {
            for c in 0..2 {
                h[(b + r) * dim + (b + c)] += s2[r][c];
                h[(b + 2 + r) * dim + (b + 2 + c)] -= s2[r][c];
            }
        }
        // Masa en sitio: M₀ (τ_x ⊗ I₂) acopla (0,1) ↔ (2,3)
        for r in 0..2 {
            h[(b + r) * dim + (b + 2 + r)] += C::new(m0, 0.0);
            h[(b + 2 + r) * dim + (b + r)] += C::new(m0, 0.0);
        }
        // Salto abierto s → s+1: −τ_− ⊗ I₂ conecta |L, s+1⟩ con ⟨R, s| (y h.c. |R, s⟩ con ⟨L, s+1|)
        if s + 1 < l {
            let bn = 4 * (s + 1);
            for r in 0..2 {
                h[(b + 2 + r) * dim + (bn + r)] -= C::new(1.0, 0.0);
                h[(bn + r) * dim + (b + 2 + r)] -= C::new(1.0, 0.0);
            }
        }
    }
    hermitian_eig(h, dim)
}

/// Extrae el par de modos Weyl de frontera (`s=0` y `s=L-1`) con energía positiva mínima.
/// Si el doblete positivo es degenerado (`|E_0 - E_1| <= 1e-10`), diagonaliza el proyector de la
/// mitad izquierda `P_L` dentro del doblete para separar las fronteras incluso ante mezcla simétrica.
pub(crate) fn kaplan_sen_edge_modes(evals: &[f64], vecs: &[C], l: usize) -> KaplanSenEdgeInfo {
    let dim = 4 * l;
    if l == 0 || evals.len() < dim || vecs.len() < dim.saturating_mul(dim) {
        return KaplanSenEdgeInfo {
            omega_left: f64::NAN,
            chi_left: 0.0,
            chi_right: 0.0,
            prof_left: vec![0.0; l],
            prof_right: vec![0.0; l],
        };
    }
    let mut pos_order: Vec<usize> = (0..dim).filter(|&i| evals[i] > 0.0).collect();
    pos_order.sort_by(|&i, &j| evals[i].total_cmp(&evals[j]));
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&i, &j| evals[i].abs().total_cmp(&evals[j].abs()));
    let candidates: Vec<usize> = if pos_order.len() >= 2 {
        pos_order.iter().copied().take(4).collect()
    } else {
        order.iter().copied().take(4).collect()
    };

    let col_vec = |idx: usize| -> Vec<C> { (0..dim).map(|r| vecs[r * dim + idx]).collect() };
    let half = l / 2;

    // Si los dos modos positivos más bajos son casi degenerados, proyectar P_L en su subespacio 2D
    let (v_left, v_right, omega_left) = if pos_order.len() >= 2
        && (evals[pos_order[0]] - evals[pos_order[1]]).abs() <= 1e-10 * (1.0 + evals[pos_order[0]].abs())
    {
        let u0 = col_vec(pos_order[0]);
        let u1 = col_vec(pos_order[1]);
        let mut p00 = 0.0;
        let mut p11 = 0.0;
        let mut p01 = C::new(0.0, 0.0);
        for s in 0..half {
            for c in 0..4 {
                let r = 4 * s + c;
                p00 += u0[r].norm_sqr();
                p11 += u1[r].norm_sqr();
                p01 += u0[r].conj() * u1[r];
            }
        }
        let mag = p01.re.hypot(p01.im);
        if mag > 1e-14 {
            let phase = p01 / mag;
            let diff = 0.5 * (p00 - p11);
            let rad = diff.hypot(mag);
            let th = 0.5 * mag.atan2(diff);
            let (sn, cs) = th.sin_cos();
            let _ = rad;
            // Autovectores exactos de [[p00, p01], [p01*, p11]]: λ+ maximiza P_L, λ- minimiza P_L
            let vl: Vec<C> = (0..dim).map(|r| u0[r] * cs + u1[r] * (phase.conj() * sn)).collect();
            let vr: Vec<C> = (0..dim).map(|r| u0[r] * (-phase * sn) + u1[r] * cs).collect();
            (vl, vr, evals[pos_order[0]].abs())
        } else if p00 >= p11 {
            (u0, u1, evals[pos_order[0]].abs())
        } else {
            (u1, u0, evals[pos_order[1]].abs())
        }
    } else {
        let (mut left_idx, mut right_idx) = (candidates[0], candidates[1.min(candidates.len() - 1)]);
        let (mut best_l, mut best_r) = (-1.0, -1.0);
        for &idx in &candidates {
            let wl: f64 = (0..half).map(|s| (0..4).map(|c| vecs[(4 * s + c) * dim + idx].norm_sqr()).sum::<f64>()).sum();
            let wr: f64 = (half..l).map(|s| (0..4).map(|c| vecs[(4 * s + c) * dim + idx].norm_sqr()).sum::<f64>()).sum();
            if wl > best_l {
                best_l = wl;
                left_idx = idx;
            }
            if wr > best_r {
                best_r = wr;
                right_idx = idx;
            }
        }
        if left_idx == right_idx && candidates.len() >= 2 {
            right_idx = if candidates[0] == left_idx { candidates[1] } else { candidates[0] };
        }
        (col_vec(left_idx), col_vec(right_idx), evals[left_idx].abs())
    };

    let calc_chiral = |v: &[C]| -> (f64, Vec<f64>) {
        let mut g5 = 0.0;
        let mut prof = vec![0.0; l];
        for (s, slot) in prof.iter_mut().enumerate() {
            let p_l = v[4 * s].norm_sqr() + v[4 * s + 1].norm_sqr();
            let p_r = v[4 * s + 2].norm_sqr() + v[4 * s + 3].norm_sqr();
            g5 += p_l - p_r;
            *slot = p_l + p_r;
        }
        (g5, prof)
    };
    let (chi_left, prof_left) = calc_chiral(&v_left);
    let (chi_right, prof_right) = calc_chiral(&v_right);
    KaplanSenEdgeInfo {
        omega_left,
        chi_left,
        chi_right,
        prof_left,
        prof_right,
    }
}

/// Verifica en una losa abierta de Kaplan–Sen de grosor `l_slab`:
/// 1) Localización exponencial del modo levógiro (`⟨γ⁵⟩ ≈ +1`) en `s = 0` y su compañero dextrógiro en `s = L − 1`.
/// 2) Dispersión sin masa `ω(k_x) = sin k_x` en el borde y ausencia de los 7 dobladores en `k = (π, 0, 0)`.
/// 3) Comparación del hueco de dobladores de un QCA local de 4 componentes (Wilson–Dirac) en `r = 0` frente a `r = 1`.
pub fn run_kaplan_sen_and_4comp_qca(l_slab: usize, m_bulk: f64) -> Vec<f64> {
    let l = l_slab.clamp(8, 20);
    let m = clamp_finite(m_bulk, 0.15, 0.85, 0.45);
    let build_and_diag = |kx: f64, ky: f64, kz: f64| -> (Vec<f64>, Vec<C>) {
        kaplan_sen_slab_eig(l, m, [kx, ky, kz], [kx.sin(), ky.sin(), kz.sin()])
    };

    // 1. Espectro y perfil en k = (0,15; 0; 0): los modos Weyl de las dos fronteras
    let kx0 = 0.15;
    let (ev0, vec0) = build_and_diag(kx0, 0.0, 0.0);
    let edge = kaplan_sen_edge_modes(&ev0, &vec0, l);
    let omega_edge = edge.omega_left;
    let omega_exact = kx0.sin();
    let chi_left = edge.chi_left;
    let chi_right = edge.chi_right;
    let prof_left = edge.prof_left;
    let prof_right = edge.prof_right;
    let net_chirality = chi_left + chi_right;
    // Razón de decaimiento exponencial prof[1]/prof[0] frente a (1 − m)²
    let decay_ratio = prof_left[1] / prof_left[0].max(1e-30);
    let decay_pred = (1.0 - m) * (1.0 - m);

    // 2. En el doblador k = (π, 0, 0), TODOS los modos deben tener hueco grande (sin doblador en el borde!)
    let (ev_dbl, _) = build_and_diag(PI, 0.0, 0.0);
    let gap_doubler = ev_dbl.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);

    // 3. Control de QCA local 3D de 4 componentes (Wilson–Dirac) en r = 0 (con dobladores) vs r = 1 (hueco limpio):
    let qca4_gap = |r_w: f64| -> f64 {
        let mut mn = f64::INFINITY;
        let pts = [
            [PI, 0.0, 0.0],
            [PI, PI, 0.0],
            [PI, PI, PI],
            [0.0, PI, 0.0],
            [0.0, 0.0, PI],
        ];
        for k in pts {
            let w_mass = r_w * ((1.0 - k[0].cos()) + (1.0 - k[1].cos()) + (1.0 - k[2].cos()));
            let e = (k[0].sin().powi(2) + k[1].sin().powi(2) + k[2].sin().powi(2) + w_mass * w_mass).sqrt();
            mn = mn.min(e);
        }
        mn
    };
    let gap_qca4_r0 = qca4_gap(0.0);
    let gap_qca4_r1 = qca4_gap(1.0);

    // Cabecera (10): [omega_edge, omega_exact, chi_left, chi_right, net_chirality, decay_ratio, decay_pred, gap_doubler, gap_qca4_r0, gap_qca4_r1, L, ...prof_left, ...prof_right]
    let mut out = vec![
        omega_edge,
        omega_exact,
        chi_left,
        chi_right,
        net_chirality,
        decay_ratio,
        decay_pred,
        gap_doubler,
        gap_qca4_r0,
        gap_qca4_r1,
        l as f64,
    ];
    out.extend_from_slice(&prof_left);
    out.extend_from_slice(&prof_right);
    out
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 16: mapa de anisotropía y asimetría CPT en redes 3D no cúbicas (SC, BCC, FCC e
    /// isotrópica SC+FCC que cancela exactamente la anisotropía direccional de orden k²Δx²).
    pub fn noncubic_lattice_lv_map(&self) -> Vec<f64> {
        run_noncubic_lattice_lv_map()
    }

    /// Fase 16: motor de verosimilitud estadística (perfil χ² minimizado sobre SO(3)) sobre
    /// catálogos reales (GRB Fermi-LAT/MAGIC/LHAASO, Kislat–Krawczynski 2017, IceCube y KM3NeT).
    /// Devuelve `[dx_95_peor, dx_5sig_peor, dx_95_med, dx_KM3_cons, dx_IceCube, K1_090510, K1_190114C, K1_221009A, K2_221009A, n_pts, log10_x, chi2_peor, chi2_med, …]`.
    pub fn real_catalog_lv_likelihood(&mut self, norients: u32) -> Vec<f64> {
        run_real_catalog_lv_likelihood(norients as usize)
    }

    /// Fase 16 (Kaplan y Sen, PRL 2024; Golterman y Shamir, 2025): fermión quiral de Weyl aislado
    /// en la frontera abierta de una red finita 4+1D (localización exponencial, desaparición de los
    /// 7 dobladores y suma de quiralidad total = 0 en el contorno cerrado) + QCA 3D de 4 componentes.
    pub fn chiral_4comp_kaplan_sen_test(&mut self, l_slab: u32, m_bulk: f32) -> Vec<f64> {
        let m = clamp_finite(m_bulk as f64, 0.15, 0.85, 0.45);
        run_kaplan_sen_and_4comp_qca(l_slab as usize, m)
    }

    /// Prioridad 1 (Lee et al., ApJ 2026 / arXiv:2606.20036): fondo cosmológico QCD-DE vs ΛCDM/CPL,
    /// cruce fantasma efectivo, condición adiabática, cocientes BAO, sistemática cosmológica LIV
    /// en integrales de Jacob–Piran y evidencia bayesiana marginalizada en SO(3) (ln B y ΔDIC).
    pub fn cosmo_qcd_de_and_liv_systematics(&self, norients: u32) -> Vec<f64> {
        run_cosmo_qcd_de_and_liv_systematics(norients as usize)
    }
}

/// Prioridad 1 (Lee et al., ApJ 2026 / arXiv:2606.20036):
/// 1) Evalúa la cosmología QCD-DE (H̄, A_q, w_DE(z), cruce fantasma z_phantom, razón adiabática
///    |Ḣ|/(H·H̄) y cocientes BAO D_M, D_H, D_V respecto a ΛCDM) frente a ΛCDM y w₀w_aCDM.
/// 2) Cuantifica la incertidumbre sistemática del fondo cosmológico sobre las integrales de
///    Jacob–Piran K_n(z) de la Vía A (GRB 090510 y GRB 221009A).
/// 3) Calcula la evidencia bayesiana marginalizada con medida de Haar en SO(3) (ln B), el ΔDIC
///    y la cota bayesiana al 95 % sobre Δx/ℓ_P para Mlodinow–Brun frente a invariancia de Lorentz.
pub fn run_cosmo_qcd_de_and_liv_systematics(norients: usize) -> Vec<f64> {
    let n_or = norients.clamp(200, 3000);
    let lcdm = FlrwModel::desi_lcdm();
    let cpl = FlrwModel::desi_w0wa();
    let qcd = FlrwModel::lee2026_qcd_de();

    let h_bar = qcd.h_bar_km_s_mpc();
    let (_, _, a_q) = qcd.qcd_beta_and_deriv(0.0);
    let w_de_z0 = qcd.w_de(0.0);
    let w_de_z15 = qcd.w_de(1.5);
    let w_de_ds = qcd.w_de(-0.99);
    let z_ph_qcd = qcd.find_phantom_crossing_z();
    let z_ph_cpl = cpl.find_phantom_crossing_z();
    let adiab_z2 = qcd.adiabatic_ratio(2.0);
    let adiab_z0 = qcd.adiabatic_ratio(0.0);
    let adiab_zm05 = qcd.adiabatic_ratio(-0.5);

    let (dm_l, dh_l, dv_l) = lcdm.bao_distances_mpc(0.7);
    let (dm_q, dh_q, dv_q) = qcd.bao_distances_mpc(0.7);
    let dm_rat = dm_q / dm_l.max(1e-30);
    let dh_rat = dh_q / dh_l.max(1e-30);
    let dv_rat = dv_q / dv_l.max(1e-30);

    // Sistemática cosmológica en las integrales LIV K_n(z) de la Vía A
    let rel_diff = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-30);
    let k1_090510_shift = rel_diff(qcd.jacob_piran_k_n(0.903, 1), lcdm.jacob_piran_k_n(0.903, 1));
    let k1_221009a_shift = rel_diff(qcd.jacob_piran_k_n(0.151, 1), lcdm.jacob_piran_k_n(0.151, 1));
    let k2_221009a_shift = rel_diff(qcd.jacob_piran_k_n(0.151, 2), lcdm.jacob_piran_k_n(0.151, 2));

    // Evidencia bayesiana SO(3) (Haar) + ΔDIC frente a invariancia de Lorentz (χ²_LI = 0)
    let j3_lims: Vec<(usize, bool, f64)> = crate::planck::KK_LIMITS
        .iter()
        .filter(|&&(j, _, _, _)| j == 3)
        .map(|&(_, m, re, lim)| (m, re, lim / 1.959964))
        .collect();
    let indices: Vec<usize> = (0..n_or).collect();
    let all_s: Vec<f64> = par_map(&indices, |&idx| {
        let mut rng = SplitMix64::new(0xBA7E_5030u64 ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let rot = random_rotation_so3([rng.next_f64(), rng.next_f64(), rng.next_f64()]);
        let k3 = exact_k3_from_rot(&rot);
        let mut s_chi2 = 0.0;
        for &(m, re, sig) in &j3_lims {
            let val = (if re { k3[m].re } else { k3[m].im }) / E_PLANCK;
            let z_score = val / sig;
            s_chi2 += z_score * z_score;
        }
        s_chi2
    });
    let s_min = all_s.iter().copied().fold(f64::INFINITY, f64::min).max(1e-30);
    let dx_95_profile = (3.8414588 / s_min).sqrt();

    // Evidencia Haar Z(x) = (1/N) Σ_R exp(−½ x² S(R)) para x = Δx/ℓ_P
    let ln_evidence_at = |x: f64| -> f64 {
        let log_likes: Vec<f64> = all_s.iter().map(|&s| -0.5 * x * x * s).collect();
        crate::research_io::log_sum_exp(&log_likes) - (all_s.len() as f64).ln()
    };
    let ln_b_1e6 = ln_evidence_at(1.0e-6);
    let ln_b_3e6 = ln_evidence_at(3.0e-6);

    // ΔDIC posterior ponderado por exp(−½ x² S(R)) sobre SO(3) en x = 10⁻⁶
    let x_ref = 1.0e-6;
    let log_w: Vec<f64> = all_s.iter().map(|&s| -0.5 * x_ref * x_ref * s).collect();
    let lse_w = crate::research_io::log_sum_exp(&log_w);
    let mut w_mean_c = 0.0;
    let mut w_mean_c2 = 0.0;
    for (&s, &lw) in all_s.iter().zip(&log_w) {
        let w = (lw - lse_w).exp();
        let c = x_ref * x_ref * s;
        w_mean_c += w * c;
        w_mean_c2 += w * c * c;
    }
    let var_c = (w_mean_c2 - w_mean_c * w_mean_c).max(0.0);
    let delta_dic_1e6 = w_mean_c + 0.5 * var_c;

    // Cota superior bayesiana al 95 % (prior plano en Δx/ℓ_P ∈ [0, 5×10⁻⁶]) marginalizando sobre SO(3)
    let nx = 250usize;
    let x_max = 5.0e-6;
    let dx_step = x_max / nx as f64;
    let mut post_x = Vec::with_capacity(nx);
    let mut tot_p = 0.0;
    for i in 0..nx {
        let x = (i as f64 + 0.5) * dx_step;
        let p = ln_evidence_at(x).exp();
        post_x.push((x, p));
        tot_p += p;
    }
    let mut cdf = 0.0;
    let mut dx_95_bayes = x_max;
    for &(x, p) in &post_x {
        cdf += p / tot_p.max(1e-300);
        if cdf >= 0.95 {
            dx_95_bayes = x;
            break;
        }
    }

    // Curva en z ∈ [−0,80; 2,50] (34 puntos) para w_DE(z), razón adiabática y cociente D_H/D_H_ΛCDM
    let n_z = 34usize;
    let mut out = Vec::with_capacity(22 + 5 * n_z);
    out.extend_from_slice(&[
        h_bar,
        a_q,
        w_de_z0,
        w_de_z15,
        w_de_ds,
        z_ph_qcd,
        z_ph_cpl,
        adiab_z2,
        adiab_z0,
        adiab_zm05,
        dm_rat,
        dh_rat,
        dv_rat,
        k1_090510_shift,
        k1_221009a_shift,
        k2_221009a_shift,
        dx_95_profile,
        dx_95_bayes,
        ln_b_1e6,
        ln_b_3e6,
        delta_dic_1e6,
        n_z as f64,
    ]);
    for i in 0..n_z {
        let z = -0.80 + 3.30 * i as f64 / (n_z - 1) as f64;
        let dh_r = if z >= 0.0 {
            lcdm.hubble_km_s_mpc(z) / qcd.hubble_km_s_mpc(z)
        } else {
            1.0
        };
        out.extend_from_slice(&[z, qcd.w_de(z), cpl.w_de(z), qcd.adiabatic_ratio(z), dh_r]);
    }
    out
}
