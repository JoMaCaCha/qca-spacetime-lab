//! Modelos cosmológicos FLRW planos enchufables (ΛCDM, CPL y QCD-DE; Lee et al., ApJ 1012, 2026).
//!
//! Extraído de `noncubic_pheno.rs` (P2-1) para que los motores interactivos de expansión
//! (`gravity.rs`, `light.rs`) funcionen bajo `--no-default-features` sin arrastrar los
//! estudios batch de fenomenología LIV ni de frontera Kaplan–Sen.

#![cfg_attr(not(feature = "research-batch"), allow(dead_code))]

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

    #[inline]
    fn valid_h0(&self) -> Option<f64> {
        let h0 = self.h0();
        if h0.is_finite() && h0 > 0.0 {
            Some(h0)
        } else {
            None
        }
    }

    /// Función de conmutación adiabática β(z), derivada a·dβ/d(ln a) y normalización A_q
    /// (Ecs. 22–23 de arXiv:2606.20036). Devuelve `(1, 0, 1)` para modelos no QCD-DE.
    pub fn qcd_beta_and_deriv(&self, z: f64) -> (f64, f64, f64) {
        let FlrwModel::QcdDe { z_q, dz_q, .. } = *self else {
            return (1.0, 0.0, 1.0);
        };
        if !(z.is_finite() && z_q.is_finite() && dz_q.is_finite()) {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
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
        let Some(h0) = self.valid_h0() else {
            return f64::NAN;
        };
        match *self {
            FlrwModel::Lcdm { omega_m, omega_r, .. } => h0 * (1.0 - omega_m - omega_r).max(0.0).sqrt(),
            FlrwModel::W0WaCdm { omega_m, omega_r, .. } => h0 * (1.0 - omega_m - omega_r).max(0.0).sqrt(),
            FlrwModel::QcdDe { omega_m, omega_r, .. } => {
                let (beta0, _, _) = self.qcd_beta_and_deriv(0.0);
                if !beta0.is_finite() || beta0 <= 0.0 {
                    return f64::NAN;
                }
                h0 * (1.0 - omega_m - omega_r).max(0.0) / beta0.max(1e-12)
            }
        }
    }

    /// Parámetro de Hubble H(z) en km/s/Mpc (Ec. 17 para QCD-DE; válido para z > −1).
    pub fn hubble_km_s_mpc(&self, z: f64) -> f64 {
        let Some(h0) = self.valid_h0() else {
            return f64::NAN;
        };
        if !z.is_finite() || z <= -1.0 {
            return if z <= -1.0 { self.h_bar_km_s_mpc() } else { f64::NAN };
        }
        let opz = 1.0 + z;
        match *self {
            FlrwModel::Lcdm { omega_m, omega_r, .. } => {
                let ode = (1.0 - omega_m - omega_r).max(0.0);
                h0 * (omega_m * opz.powi(3) + omega_r * opz.powi(4) + ode).max(0.0).sqrt()
            }
            FlrwModel::W0WaCdm { omega_m, omega_r, w0, wa, .. } => {
                let ode = (1.0 - omega_m - omega_r).max(0.0);
                let f_de = opz.powf(3.0 * (1.0 + w0 + wa)) * (-3.0 * wa * z / opz).exp();
                h0 * (omega_m * opz.powi(3) + omega_r * opz.powi(4) + ode * f_de).max(0.0).sqrt()
            }
            FlrwModel::QcdDe { omega_m, omega_r, .. } => {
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
        let Some(h0) = self.valid_h0() else {
            return f64::NAN;
        };
        self.hubble_km_s_mpc(z) / h0
    }

    /// Derivada temporal Ḣ(z) en (km/s/Mpc)² (Ec. 20 exacta para QCD-DE).
    pub fn h_dot_km_s_mpc2(&self, z: f64) -> f64 {
        let Some(h0) = self.valid_h0() else {
            return f64::NAN;
        };
        if !z.is_finite() || z <= -1.0 {
            return if z <= -1.0 { 0.0 } else { f64::NAN };
        }
        let opz = 1.0 + z;
        let h = self.hubble_km_s_mpc(z);
        match *self {
            FlrwModel::Lcdm { omega_m, omega_r, .. } => {
                -0.5 * h0 * h0 * (3.0 * omega_m * opz.powi(3) + 4.0 * omega_r * opz.powi(4))
            }
            FlrwModel::W0WaCdm { omega_m, omega_r, w0, wa, .. } => {
                let ode = (1.0 - omega_m - omega_r).max(0.0);
                let w_de = w0 + wa * z / opz;
                let f_de = opz.powf(3.0 * (1.0 + w0 + wa)) * (-3.0 * wa * z / opz).exp();
                -0.5 * h0 * h0
                    * (3.0 * omega_m * opz.powi(3) + 4.0 * omega_r * opz.powi(4) + 3.0 * (1.0 + w_de) * ode * f_de)
            }
            FlrwModel::QcdDe { omega_m, omega_r, .. } => {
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
        if !(h.is_finite() && h_bar.is_finite() && h_dot.is_finite()) || h <= 0.0 || h_bar <= 0.0 {
            return f64::NAN;
        }
        h_dot.abs() / (h * h_bar).max(1e-30)
    }

    /// Ecuación de estado efectiva de energía oscura w_DE(z) = P_DE / ρ_DE (Ecs. 18–20).
    pub fn w_de(&self, z: f64) -> f64 {
        let Some(h0) = self.valid_h0() else {
            return f64::NAN;
        };
        if !z.is_finite() {
            return f64::NAN;
        }
        if z <= -1.0 {
            return -1.0;
        }
        let opz = 1.0 + z;
        match *self {
            FlrwModel::Lcdm { .. } => -1.0,
            FlrwModel::W0WaCdm { w0, wa, .. } => w0 + wa * z / opz,
            FlrwModel::QcdDe { omega_r, .. } => {
                let h = self.hubble_km_s_mpc(z);
                let h_bar = self.h_bar_km_s_mpc();
                let (beta, _, _) = self.qcd_beta_and_deriv(z);
                let h_dot = self.h_dot_km_s_mpc2(z);
                let denom = 3.0 * h_bar * h * beta;
                if !denom.is_finite() {
                    return f64::NAN;
                }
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
        if self.valid_h0().is_none() || matches!(self, FlrwModel::Lcdm { .. }) {
            return f64::NAN;
        }
        let mut lo = 0.0f64;
        let mut f_lo = self.w_de(lo) + 1.0;
        for step in 1..=300 {
            let hi = 3.0 * step as f64 / 300.0;
            let f_hi = self.w_de(hi) + 1.0;
            if f_lo.is_finite() && f_hi.is_finite() {
                if (f_lo < 0.0 && f_hi > 0.0) || (f_lo > 0.0 && f_hi < 0.0) {
                    let mut a = lo;
                    let mut b = hi;
                    let mut fa = f_lo;
                    for _ in 0..60 {
                        let mid = 0.5 * (a + b);
                        let fm = self.w_de(mid) + 1.0;
                        if (fa < 0.0 && fm <= 0.0) || (fa > 0.0 && fm >= 0.0) {
                            a = mid;
                            fa = fm;
                        } else {
                            b = mid;
                        }
                    }
                    return 0.5 * (a + b);
                }
                if f_hi == 0.0 && f_lo != 0.0 && step < 300 {
                    let f_next = self.w_de(3.0 * (step + 1) as f64 / 300.0) + 1.0;
                    if f_next.is_finite() && ((f_lo < 0.0 && f_next > 0.0) || (f_lo > 0.0 && f_next < 0.0)) {
                        return hi;
                    }
                }
            }
            lo = hi;
            f_lo = f_hi;
        }
        f64::NAN
    }

    /// Distancia comóvil transversal D_M(z) = ∫_0^z c/H(z') dz' en Mpc (universo plano, punto medio 400 pasos).
    pub fn comoving_distance_mpc(&self, z: f64) -> f64 {
        if self.valid_h0().is_none() || !z.is_finite() {
            return f64::NAN;
        }
        if z <= 0.0 {
            return 0.0;
        }
        let steps = 400usize;
        let dz = z / steps as f64;
        let mut sum = 0.0;
        for i in 0..steps {
            let zp = (i as f64 + 0.5) * dz;
            let h = self.hubble_km_s_mpc(zp);
            if !h.is_finite() || h <= 0.0 {
                return f64::NAN;
            }
            sum += C_KM_S / h;
        }
        sum * dz
    }

    /// Tres indicadores de distancia BAO (Ec. 31 de arXiv:2606.20036) en Mpc: `(D_M, D_H, D_V)`.
    pub fn bao_distances_mpc(&self, z: f64) -> (f64, f64, f64) {
        if self.valid_h0().is_none() || !z.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let dm = self.comoving_distance_mpc(z);
        let h = self.hubble_km_s_mpc(z);
        if !h.is_finite() || h <= 0.0 {
            return (dm, f64::NAN, f64::NAN);
        }
        let dh = C_KM_S / h;
        let dv = (z.max(0.0) * dm * dm * dh).cbrt();
        (dm, dh, dv)
    }

    /// Integral cosmológica de distancia de Jacob–Piran (2008) K_n(z) en segundos:
    ///   K_n(z) = ((1 + n) / (2 H₀)) ∫_0^z (1 + z')^n / E(z') dz'.
    pub fn jacob_piran_k_n(&self, z: f64, n: i32) -> f64 {
        let Some(h0) = self.valid_h0() else {
            return f64::NAN;
        };
        if !z.is_finite() {
            return f64::NAN;
        }
        if z <= 0.0 {
            return 0.0;
        }
        let inv_h0 = MPC_PER_KM_S_IN_SEC / h0;
        let steps = 400usize;
        let dz = z / steps as f64;
        let mut sum = 0.0;
        for i in 0..steps {
            let zp = (i as f64 + 0.5) * dz;
            let ez = self.e_of_z(zp);
            if !ez.is_finite() || ez <= 0.0 {
                return f64::NAN;
            }
            sum += (1.0 + zp).powi(n) / ez;
        }
        0.5 * (1 + n) as f64 * inv_h0 * sum * dz
    }
}
