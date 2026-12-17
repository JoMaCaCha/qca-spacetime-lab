//! Fase 18 — Vía C: Restauración infrarroja de Lorentz mediante confinamiento gauge en QED 1+1D
//! de dos sabores (modelo de Schwinger cuántico de dos especies con distinta velocidad desnuda
//! v_A ≠ v_B acopladas al MISMO campo eléctrico cuantizado E_r, conservando EXACTAMENTE
//! U(1)_A × U(1)_B sin mezcla de sabor!) + motor DMRG variacional con bloques explícitos de carga
//! U(1) y MPO exacto D = 7 sin corte del campo eléctrico.
//!
//! Predicción analítica exacta de bosonización (Coleman 1976 generalizado a v_A ≠ v_B):
//!   - Para J = 0: dos modos sin masa independientes (c = 2) con velocidades v_A y v_B.
//!   - Para J > 0: el modo de carga simétrica φ_+ adquiere la masa del bosón de Schwinger
//!     M_S = √(2 J (v_A + v_B) / π), mientras el modo neutro antisimétrico φ_- permanece
//!     exactamente sin masa (c_CFT = 1) e iguala las velocidades infrarrojas de AMBAS especies A y B
//!     a la **media geométrica exacta** v_IR = √(v_A · v_B), con transferencia de sabor ΔN_B ≡ 0!
//!
//! Submódulos:
//! - `exact_ed`: diagonalización exacta U(1)_A × U(1)_B y extracción del polo infrarrojo ω_IR.
//! - `u1_mps`: MPO exacto, motor MPS/DMRG genérico por bloques de carga U(1) y SVD/LQ sin copias.
//! - `tdvp`: integrador 2-site U(1)-TDVP con Krylov plano reutilizable y diagrama BKT.
//! - `studies`: estudios de vacío θ, restauración infrarroja de Lorentz y escalado CFT al continuo.

mod exact_ed;
mod studies;
mod tdvp;
mod u1_mps;

pub use studies::{
    run_schwinger_theta_vacuum_study, run_via_c_continuum_and_scaling,
    run_via_c_schwinger2f_lorentz, schwinger_1f_theta_exact_ed, schwinger_1f_theta_exact_mpo,
};
pub(crate) use studies::run_via_c_continuum_and_scaling_ex;
#[cfg(test)]
pub(crate) use tdvp::{estimate_u1_tdvp_bytes, krylov_expm_complex, tdvp_2site_step_ws, TdvpWorkspace};
pub use tdvp::{run_via_c_chi_convergence, run_via_c_tdvp_and_bkt_diagram, tdvp_2site_step};
#[cfg(test)]
pub(crate) use u1_mps::estimate_u1_dmrg_bytes;
pub use u1_mps::{
    run_u1_dmrg, schwinger_2f_exact_mpo, MpsScalar, U1Cmps, U1Mpo, U1MpoSite, U1MpoTerm, U1Mps,
    U1MpsGen,
};

use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

/// Exportación WASM libre (sin estado) de Vía C Fase 18 (`via_c_schwinger2f_lorentz`).
#[wasm_bindgen]
pub fn batch_via_c_schwinger2f_lorentz(n_rungs_ex: u32, chi_u1: u32) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let (nr, chi) = ((n_rungs_ex as usize).min(8), (chi_u1 as usize).min(40));
    #[cfg(not(target_arch = "wasm32"))]
    let (nr, chi) = (n_rungs_ex as usize, chi_u1 as usize);
    run_via_c_schwinger2f_lorentz(nr, chi)
}

/// Exportación WASM libre (sin estado) de Vía C Fase 19 (`via_c_continuum_and_scaling`).
#[wasm_bindgen]
pub fn batch_via_c_continuum_and_scaling(include_nr32: bool, chi_u1: u32) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let (inc10, inc32, chi) = {
        let _ = include_nr32;
        (false, false, (chi_u1 as usize).min(44))
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (inc10, inc32, chi) = (true, include_nr32, chi_u1 as usize);
    run_via_c_continuum_and_scaling_ex(inc10, inc32, chi)
}

/// Exportación WASM libre (sin estado) de Vía C Fase 20 (`via_c_tdvp_and_bkt_diagram`).
#[wasm_bindgen]
pub fn batch_via_c_tdvp_and_bkt_diagram(nr_tdvp: u32, chi_tdvp: u32) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let (nr, chi) = ((nr_tdvp as usize).min(12), (chi_tdvp as usize).min(32));
    #[cfg(not(target_arch = "wasm32"))]
    let (nr, chi) = (nr_tdvp as usize, chi_tdvp as usize);
    run_via_c_tdvp_and_bkt_diagram(nr, chi)
}

/// Exportación WASM libre (sin estado) del estudio de vacío topológico θ (`schwinger_theta_vacuum_study`).
#[wasm_bindgen]
pub fn batch_schwinger_theta_vacuum_study(chi_u1: u32) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let chi = (chi_u1 as usize).clamp(16, 28);
    #[cfg(not(target_arch = "wasm32"))]
    let chi = (chi_u1 as usize).clamp(16, 48);
    run_schwinger_theta_vacuum_study(chi)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 18 (Vía C): restauración infrarroja de Lorentz a la media geométrica √(v_A v_B) mediante
    /// confinamiento gauge en el modelo de Schwinger cuántico de dos sabores (U(1)_A × U(1)_B exacto)
    /// + motor DMRG variacional con conservación explícita de bloques de carga U(1).
    pub fn via_c_schwinger2f_lorentz(&self, n_rungs_ex: u32, chi_u1: u32) -> Vec<f64> {
        batch_via_c_schwinger2f_lorentz(n_rungs_ex, chi_u1)
    }

    /// Fase 19 (Vía C): extrapolación al continuo de v_IR(N_r → ∞) → √(v_A v_B) a M_S·L = const,
    /// escalado multi-tamaño Calabrese–Cardy en U(1)-DMRG (N_r = 8, 12, 16, 24[, 32]) verificando
    /// c_CFT(J=0) → 2 vs c_CFT(J=1) → 1, y contraste cuantitativo frente a QED 3+1D Coulomb.
    pub fn via_c_continuum_and_scaling(&self, include_nr32: bool, chi_u1: u32) -> Vec<f64> {
        batch_via_c_continuum_and_scaling(include_nr32, chi_u1)
    }

    /// Fase 20 (Vía C — 2-site U(1)-TDVP en tiempo real + diagrama de fases BKT):
    /// evoluciona en tiempo real paquetes locales de densidad en cadenas de L = 24–32 sitios (2³² estados)
    /// para medir la igualación del frente de onda v_A^LC ≈ v_B^LC al encender J, y mapea la transición
    /// de Néel inducida por Δ_ef = (v_A² + v_B²)/(2 v_A v_B) > 1 en (J, v_B/v_A).
    pub fn via_c_tdvp_and_bkt_diagram(&self, nr_tdvp: u32, chi_tdvp: u32) -> Vec<f64> {
        batch_via_c_tdvp_and_bkt_diagram(nr_tdvp, chi_tdvp)
    }

    /// Prioridad 3 (contraste microscópico de arXiv:2606.20036): vacío topológico θ del modelo de
    /// Schwinger cuántico 1+1D (U(1)-DMRG exacto D = 5, susceptibilidad χ_top, salto de Coleman,
    /// escalado 1/L en volumen finito y rampa adiabática vs. quench con 2-site U(1)-TDVP).
    pub fn schwinger_theta_vacuum_study(&self, chi_u1: u32) -> Vec<f64> {
        batch_schwinger_theta_vacuum_study(chi_u1)
    }
}
