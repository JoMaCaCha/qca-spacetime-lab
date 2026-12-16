//! # Juego de la Vida Cuántico (Rust + WebAssembly)
//!
//! Caminata cuántica discreta en una malla toroidal 2D (W × H, 4 canales) o 3D (W × H × P,
//! 6 canales) con una no linealidad Kerr saturable. Las estructuras localizadas (solitones)
//! *emergen* de reglas locales en un régimen pre-térmico (§3 de la especificación).
//!
//! Qué es y qué no: es una onda **clásica** de campo medio, no lineal y sin entrelazamiento,
//! sobre una red fija. Está inspirada en los autómatas celulares cuánticos propuestos como
//! modelos discretos del espacio-tiempo, pero no es uno de ellos. El nombre "Juego de la Vida
//! Cuántico" ya se usó para autómatas celulares cuánticos unitarios con entrelazamiento
//! (Arrighi y Grattage, 2010; Bleh, Calarco y Montangero, 2012): este modelo no es de ese tipo.
//!
//! Un paso: Moneda → Vibración (fase saturable acoplada a los vecinos) → Desplazamiento → Capacidad.

use rustfft::num_complex::Complex;
use wasm_bindgen::prelude::*;

mod analog;
mod analysis;
mod bosons;
mod condensate;
mod dark_matter_tf;
mod dirac2d;
mod dmrg;
mod em;
mod envelope;
mod ergo;
mod fftn;
mod floquet;
mod flavour;
mod frontier;
mod gaussian_open;
mod gravity;
mod higgs;
mod kaplan;
mod light;
mod linalg;
mod metric;
mod mps;
mod noncubic_pheno;
mod open_quantum;
mod pairs;
mod planck;
mod plasma;
mod qgravity;
mod render;
pub mod research_io;
mod rng;
mod seed;
mod skyrme;
mod sm;
mod spacetime;
mod spectral;
mod spinor;
mod string;
mod studies;
mod sun;
mod twd;
mod unruh;
mod util;
pub use util::{max_propagating_nan, par_map, par_map_indexed};

/// Fachada pública de estudios por lotes sin estado (Fases 12–20).
/// Permite a `qsu_cli`, consumidores nativos y llamadas WASM libres ejecutar estudios directamente
/// sin instanciar un `QuantumSpacetimeUniverse` ficticio, manteniendo la ABI de métodos intacta.
pub mod batch {
    pub use crate::dmrg::{run_dmrg_xxz_cft_scaling, run_two_species_lorentz_rg};
    pub use crate::envelope::{
        batch_discover_envelope_equation, batch_envelope_eft_complexity, run_discover_envelope_equation,
        run_envelope_eft_complexity,
    };
    pub use crate::frontier::{
        compute_collins_one_loop_lv, fermion_cpt_cohen_glashow_bounds, run_discover_discrete_floquet_map,
        search_3d_lightlike_obstruction,
    };
    pub use crate::gaussian_open::run_gaussian_same_purity_comparison;
    pub use crate::metric::run_clock_interferometry_witness;
    pub use crate::mps::{
        run_mps_interacting_velocity, run_mps_schwinger_confinement, run_mps_schwinger_string_breaking,
    };
    pub use crate::noncubic_pheno::{
        run_cosmo_qcd_de_and_liv_systematics, run_kaplan_sen_and_4comp_qca, run_noncubic_lattice_lv_map,
        run_real_catalog_lv_likelihood, FlrwModel,
    };
    pub use crate::open_quantum::{
        run_proper_time_superoscillation, run_reverse_physics_high_entropy_limit,
        run_reverse_physics_hilbert_topology, run_reverse_physics_lindblad_measurement,
    };
    pub use crate::qgravity::{
        run_causal_set_bd_mc, run_spin2_emergent_gravity_check, run_su2_4d_mc, run_su2_4d_topological_mc,
        su2_4d_clover_flux_calibration,
    };
    pub use crate::spacetime::{run_causal_set_analysis, run_dynamic_graph_walk};
    pub use crate::studies::{
        batch_study1_two_species_lorentz_phases, batch_study2_3d_qca_triple_classification,
        batch_study3_causal_set_matter_backreaction, run_study1_two_species_lorentz_phases,
        run_study2_3d_qca_triple_classification, run_study3_causal_set_matter_backreaction,
    };
    pub use crate::via_a_qca4::{
        batch_via_a_chiral_kaplan_sen_n4, batch_via_a_coupled_yee4_3d, batch_via_a_realspace_n4_qca,
        run_via_a_chiral_kaplan_sen_n4, run_via_a_coupled_yee4_3d, run_via_a_realspace_n4_qca,
    };
    pub use crate::via_b_causal_pt::{
        batch_via_b_adaptive_fss, batch_via_b_causal_pt_scaling, batch_via_b_multichain_rhat,
        batch_via_b_wl_and_matter_sweep, run_via_b_adaptive_fss_compact, run_via_b_causal_pt_scaling,
        run_via_b_multichain_rhat, run_via_b_wl_and_matter_sweep,
    };
    pub use crate::via_c_schwinger2f::{
        batch_schwinger_theta_vacuum_study, batch_via_c_continuum_and_scaling,
        batch_via_c_schwinger2f_lorentz, batch_via_c_tdvp_and_bkt_diagram, run_schwinger_theta_vacuum_study,
        run_via_c_continuum_and_scaling, run_via_c_schwinger2f_lorentz, run_via_c_tdvp_and_bkt_diagram,
    };
}
pub mod via_a_qca4;
pub mod via_b_causal_pt;
#[cfg(not(target_arch = "wasm32"))]
mod via_b_checkpoint_json;
pub mod via_c_schwinger2f;
mod vortex;
mod walk;
mod walls;
mod weyl;
mod yangmills;

#[cfg(test)]
mod tests;

pub use walk::apply_coin;

/// Número máximo de solitones que guarda el análisis.
pub(crate) const MAX_SOLITONS: usize = 2048;
/// Floats por solitón en `soliton_stats_ptr`.
pub(crate) const SOLITON_FIELDS: usize = 12;
/// Tope global de celdas de la malla para impedir desbordamientos de `usize` de 32 bits y OOM en WASM.
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_CELLS: usize = 1_048_576;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_CELLS: usize = 4_194_304;
/// Presupuesto máximo de memoria (bytes) para búferes de subsistemas pesados (SU(N), espinores, Higgs).
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_MODE_BYTES: usize = 384 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_MODE_BYTES: usize = 2048 * 1024 * 1024;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn warn(s: &str);
}

/// Motor evolutivo exclusivo activo en el universo (reemplaza la cascada de banderas en `step`,
/// `render_rgba` y `clear`, y gobierna la residencia en memoria de los búferes de materia).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ActiveEngine {
    Grover,
    Higgs,
    Dirac2d,
    Flavour,
    Spinor,
    Light,
    Kaplan,
    StandardModel,
    WilsonDirac3d,
    Skyrme,
    Floquet,
    AnalogStrip,
    AnalogBatch,
}

/// Estado exclusivo de escenarios autónomos cuya evolución reemplaza a la malla base.
/// Garantiza por construcción (tipo suma) que solo un escenario autónomo reside en memoria a la vez.
pub(crate) enum ScenarioState {
    Base,
    Light(Box<light::Light>),
    Kaplan(Box<kaplan::Kaplan>),
    WilsonDirac3d(Box<twd::Twd>),
    Skyrme(Box<skyrme::Skyrme>),
    Floquet(Box<floquet::Floquet>),
}

impl ScenarioState {
    #[inline]
    pub(crate) fn light(&self) -> Option<&light::Light> {
        match self {
            Self::Light(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn light_mut(&mut self) -> Option<&mut light::Light> {
        match self {
            Self::Light(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn kaplan(&self) -> Option<&kaplan::Kaplan> {
        match self {
            Self::Kaplan(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn kaplan_mut(&mut self) -> Option<&mut kaplan::Kaplan> {
        match self {
            Self::Kaplan(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn twd(&self) -> Option<&twd::Twd> {
        match self {
            Self::WilsonDirac3d(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn twd_mut(&mut self) -> Option<&mut twd::Twd> {
        match self {
            Self::WilsonDirac3d(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn skyrme(&self) -> Option<&skyrme::Skyrme> {
        match self {
            Self::Skyrme(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn skyrme_mut(&mut self) -> Option<&mut skyrme::Skyrme> {
        match self {
            Self::Skyrme(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn floquet(&self) -> Option<&floquet::Floquet> {
        match self {
            Self::Floquet(s) => Some(s),
            _ => None,
        }
    }
    #[inline]
    pub(crate) fn floquet_mut(&mut self) -> Option<&mut floquet::Floquet> {
        match self {
            Self::Floquet(s) => Some(s),
            _ => None,
        }
    }
}

/// Potencial conforme del escenario Dirac 2D (§2.15): `m(r) = m₀·Ω(r)`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ConformalPotential {
    pub(crate) kind: u32,
    pub(crate) amp: f64,
    pub(crate) pos: [f64; 2],
    pub(crate) width: f64,
    pub(crate) m0: f64,
}

impl ConformalPotential {
    pub(crate) const fn new() -> Self {
        Self {
            kind: 0,
            amp: 0.0,
            pos: [0.0; 2],
            width: 1.0,
            m0: 0.0,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.kind = 0;
    }
}

/// El universo: la malla, sus búferes planos y todos los modos.
/// Laboratorios *batch* fuera de malla desacoplados del estado de red interactivo.
pub(crate) struct BatchLabs {
    /// Laboratorio de pares (§2.23): no usa la malla.
    pub(crate) pairs: pairs::PairLab,
    /// Fase 14: sistemas cuánticos abiertos de pocos modos (falso vacío y Wigner).
    pub(crate) oq: open_quantum::OpenQuantum,
    /// Búferes de salida por lotes independientes del escenario activo (sin aliasing entre métodos).
    pub(crate) twd_out: Vec<f64>,
    pub(crate) sky_quant: Vec<f64>,
    pub(crate) tf_radial: Vec<f64>,
    pub(crate) vortex_bdg: Vec<f64>,
    pub(crate) lorentz_lv: Vec<f64>,
    pub(crate) photon_rot: Vec<f64>,
    pub(crate) unruh_occ: Vec<f64>,
}

impl BatchLabs {
    pub(crate) fn new() -> Self {
        BatchLabs {
            pairs: pairs::PairLab::new(),
            oq: open_quantum::OpenQuantum::new(),
            twd_out: Vec::new(),
            sky_quant: Vec::new(),
            tf_radial: Vec::new(),
            vortex_bdg: Vec::new(),
            lorentz_lv: Vec::new(),
            photon_rot: Vec::new(),
            unruh_occ: Vec::new(),
        }
    }

    /// Libera todos los búferes de resultados y estados *batch* fuera de malla.
    pub(crate) fn release(&mut self) {
        self.pairs = pairs::PairLab::new();
        self.oq = open_quantum::OpenQuantum::new();
        self.twd_out = Vec::new();
        self.sky_quant = Vec::new();
        self.tf_radial = Vec::new();
        self.vortex_bdg = Vec::new();
        self.lorentz_lv = Vec::new();
        self.photon_rot = Vec::new();
        self.unruh_occ = Vec::new();
    }
}

#[wasm_bindgen]
pub struct QuantumSpacetimeUniverse {
    // --- motor activo ---
    pub(crate) engine: ActiveEngine,
    // --- geometría ---
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) d: usize,
    pub(crate) dim: usize,
    /// Canales del escenario activo (4 en 2D, 6 en 3D; 2 en Dirac 2D…).
    pub(crate) nc: usize,
    /// Canales máximos de la malla (4 en 2D, 6 en 3D): tamaño reservado por celda.
    pub(crate) nc_max: usize,
    pub(crate) n: usize,
    // --- parámetros de la regla ---
    pub(crate) mass: f32,
    pub(crate) cos_m: f32,
    pub(crate) sin_m: f32,
    pub(crate) g: f32,
    pub(crate) e_max: f32,
    pub(crate) alpha: f32,
    pub(crate) e_cap: f32,
    // --- campo (doble búfer AoS: [Re ψ0, Im ψ0, Re ψ1, Im ψ1, …] por celda) ---
    pub(crate) buffer_read: Vec<f32>,
    pub(crate) buffer_write: Vec<f32>,
    pub(crate) e_eff: Vec<f32>,
    pub(crate) potential: Vec<f32>,
    pub(crate) wall: Vec<u8>,
    pub(crate) has_walls: bool,
    pub(crate) has_potential: bool,
    // --- tope (§2.5) ---
    pub(crate) cap_stack: std::collections::VecDeque<u32>,
    pub(crate) cap_flag: Vec<u8>,
    pub(crate) cap_shadow: Vec<f64>,
    pub(crate) cap_touched: Vec<u8>,
    pub(crate) cap_touched_list: Vec<u32>,
    pub(crate) cap_max_iters: usize,
    pub(crate) cap_steps_active: u64,
    pub(crate) cap_last_iters: u32,
    pub(crate) steps_total: u64,
    // --- tiempo ---
    pub(crate) t: u32,
    pub(crate) theta_ref: f64,
    // --- escenario y vista ---
    pub(crate) scenario: u32,
    pub(crate) render_mode: u32,
    pub(crate) view: u32,
    pub(crate) slice: usize,
    /// Exponente del brillo b = (E_eff/E_max)^γ (0,5 por defecto, §4.4).
    pub(crate) brightness_gamma: f32,
    pub(crate) image: Vec<u8>,
    pub(crate) render_scratch: render::RenderScratch,
    pub(crate) message: String,
    // --- análisis ---
    pub(crate) fft: Option<fftn::FftN>,
    pub(crate) cbuf: Vec<Complex<f64>>,
    pub(crate) spectrum: Vec<f32>,
    pub(crate) spectrum_count: Vec<u32>,
    pub(crate) spectrum_len: usize,
    pub(crate) spectrum_scratch: analysis::SpectrumScratch,
    pub(crate) sol: analysis::SolitonAnalyzer,
    pub(crate) radial: Vec<f64>,
    // --- modo gravedad (§2.6) ---
    pub(crate) grav: gravity::Gravity,
    // --- escenario de vórtices (§2.7) ---
    pub(crate) vort: vortex::VortexState,
    // --- modo electromagnetismo U(1) (§2.9) ---
    pub(crate) em: em::EmField,
    // --- espectro por autocorrelación (§2.10) ---
    pub(crate) autocorr: spectral::AutoCorr,
    // --- color: N = 1 (U(1) o sin campo), 2 = SU(2), 3 = SU(3) (§2.11, §2.14) ---
    pub(crate) ncol: usize,
    pub(crate) ym: yangmills::YmField,
    pub(crate) ym_dens_max: f32,
    // --- campo de Higgs (§2.12): con él activo, la materia queda en pausa ---
    pub(crate) higgs: higgs::HiggsField,
    // --- masa de Dirac por celda y Higgs de Yukawa (§2.13) ---
    pub(crate) dmass: walls::DiracMass,
    // --- instantáneas de E para el análisis del modo que crece (§3.16) ---
    pub(crate) modes: condensate::ModeCapture,
    // --- Dirac 3D y Weyl: espinores en f64 (§2.16 y §2.17) ---
    pub(crate) sw: spinor::SpinorWalk,
    /// Norma de los paquetes de Dirac 3D que se inyecten (`set_packet_norm`).
    pub(crate) packet_norm: f64,
    // --- estado exclusivo de escenarios autónomos (luz, Kaplan, Wilson–Dirac 3D, Skyrme, Floquet) ---
    pub(crate) scenario_state: ScenarioState,
    // --- potencial conforme de la caminata de Dirac 2D (§2.15): m(r) = m₀·Ω(r) ---
    pub(crate) conf: ConformalPotential,
    // --- mezcla de sabores en el Dirac 2D/1D (§2.22) ---
    pub(crate) fl: flavour::Flavour,
    // --- escenario 6: el modelo estándar clásico (§2.21 y §2.22) ---
    pub(crate) sm: sm::Sm,
    // --- producción clásica de bosones (§2.24) ---
    pub(crate) bos: bosons::Bosons,
    // --- escenario 10: gravedad análoga (§2.28) ---
    pub(crate) an: analog::Analog,
    // --- laboratorios batch fuera de malla (pares, sistemas abiertos, TWD homogéneo, Skyrme ANW) ---
    pub(crate) batch: BatchLabs,
}

impl QuantumSpacetimeUniverse {
    #[inline(always)]
    pub(crate) fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.h + y) * self.w + x
    }

    #[inline]
    pub(crate) fn coords(&self, i: usize) -> (usize, usize, usize) {
        (i % self.w, (i / self.w) % self.h, i / (self.w * self.h))
    }

    /// Celda envuelta en el toro a partir de coordenadas con signo (en 2D, z se ignora).
    #[inline]
    pub(crate) fn wrap_cell(&self, x: i32, y: i32, z: i32) -> usize {
        let xx = util::wrap_i(x, self.w);
        let yy = util::wrap_i(y, self.h);
        let zz = if self.dim == 3 { util::wrap_i(z, self.d) } else { 0 };
        self.idx(xx, yy, zz)
    }

    /// Amplitudes complejas por celda (`n_c * ncol`).
    #[inline]
    pub(crate) fn namp(&self) -> usize {
        self.nc * self.ncol
    }

    /// Floats por celda: 2·n_c·N (con N colores; N = 1 sin color).
    #[inline]
    pub(crate) fn stride(&self) -> usize {
        2 * self.nc * self.ncol
    }

    pub(crate) fn set_message(&mut self, msg: &str) {
        self.message = msg.to_string();
        #[cfg(target_arch = "wasm32")]
        warn(msg);
    }

    /// Verifica con aritmética comprobada que la reserva estimada no exceda `MAX_MODE_BYTES`.
    pub(crate) fn check_mode_budget(&mut self, bytes: Option<usize>, label: &str) -> bool {
        match bytes {
            Some(b) if b <= MAX_MODE_BYTES => true,
            _ => {
                self.set_message(&format!(
                    "Malla demasiado grande para {label} (excede el presupuesto de memoria de {} MiB).",
                    MAX_MODE_BYTES / (1024 * 1024)
                ));
                false
            }
        }
    }

    /// m\* de la banda focalizante: ω(k) ≈ m + |k|²/(2m\*), con m\* = dim·tan m (derivado de la
    /// relación de dispersión exacta de la moneda de Grover; m\* ≈ 1,09 en 2D y ≈ 1,64 en 3D con m = 0,5).
    /// Se acota `m` por debajo de π/2 en f64 para evitar que el redondeo `f32::FRAC_PI_2 > π/2` dé tan(m) < 0.
    pub(crate) fn band_mass(&self) -> f64 {
        let m = (self.mass as f64).clamp(0.0, std::f64::consts::FRAC_PI_2 - 1e-6);
        self.dim as f64 * m.tan()
    }

    // --- Ganchos de los modos que amplían el paso de la materia (fases posteriores) ---
    #[inline(always)]
    pub(crate) fn gravity_phase_active(&self) -> bool {
        (self.grav.mode != 0 || self.grav.has_ext) && self.grav.gamma_eff() != 0.0
    }
    #[inline(always)]
    pub(crate) fn u1_active(&self) -> bool {
        self.em.mode != 0
    }
    pub(crate) fn u1_matter_step<const NC: usize>(&mut self) {
        if self.e_cap > 0.0 {
            self.ensure_cap_buffers();
        }
        self.grover_u1_step::<NC>();
    }
    #[inline]
    pub(crate) fn spectrum_l_min(&self) -> usize {
        [self.w, self.h, self.d].into_iter().filter(|&x| x > 1).min().unwrap_or(2)
    }
    #[inline(always)]
    pub(crate) fn u1_books_capacity(&self) -> bool {
        self.em.mode == 2 && self.em.book_capacity
    }
    pub(crate) fn book_capacity_current(&mut self, from: usize, to: usize, axis: usize, dir: i32, amount: f64) {
        self.em_book(from, to, axis, dir, amount);
    }
    pub(crate) fn after_matter_step(&mut self) {
        if self.ncol > 1 {
            self.ym_after_step();
        } else if self.em.mode != 0 {
            self.em_after_step();
        }
        if self.grav.mode != 0 || self.grav.exp_on {
            self.gravity_after_step();
        }
    }

    /// Inicializa perezosamente el planificador FFT de la malla reutilizando `PLANNER_F64`.
    pub(crate) fn ensure_fft(&mut self) {
        if self.fft.is_none() {
            self.fft = Some(fftn::FftN::new(self.w, self.h, self.d));
        }
    }

    /// Determina el motor exclusivo activo a partir del escenario y banderas de subsistema.
    pub(crate) fn compute_engine(&self) -> ActiveEngine {
        if self.sm.active {
            ActiveEngine::StandardModel
        } else if self.scenario_state.twd().is_some_and(|t| t.active) {
            ActiveEngine::WilsonDirac3d
        } else if self.scenario == 8 {
            ActiveEngine::Skyrme
        } else if self.scenario == 9 {
            ActiveEngine::Floquet
        } else if self.scenario == 10 && self.an.setup == 0 {
            ActiveEngine::AnalogStrip
        } else if self.scenario == 10 && matches!(self.an.setup, 1 | 4) {
            ActiveEngine::AnalogBatch
        } else if self.higgs.mode != 0 {
            ActiveEngine::Higgs
        } else if self.fl.active {
            ActiveEngine::Flavour
        } else if self.scenario == 5 {
            ActiveEngine::Kaplan
        } else if self.scenario == 4 {
            ActiveEngine::Light
        } else if self.sw.active {
            ActiveEngine::Spinor
        } else if self.scenario == 2 && self.dim == 2 {
            ActiveEngine::Dirac2d
        } else {
            ActiveEngine::Grover
        }
    }

    /// Comprueba si `buffer_read` está dimensionado para el stride actual de la malla.
    #[inline]
    pub(crate) fn has_matter_read(&self) -> bool {
        self.buffer_read.len() >= self.n.saturating_mul(self.stride())
    }

    /// Asegura o libera los búferes de materia (`buffer_read`, `buffer_write`, `e_eff`) según el
    /// motor activo para evitar memoria ociosa en escenarios autónomos (SM, Higgs, Twd, Skyrme…).
    /// Verifica `check_mode_budget` y usa `try_reserve_exact` para evitar abortos OOM en `wasm32`.
    pub(crate) fn ensure_matter_buffers(&mut self, need_read: bool, need_write: bool, need_e_eff: bool) {
        let Some(len) = self
            .n
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.nc.max(1)))
            .and_then(|v| v.checked_mul(self.ncol.max(1)))
        else {
            self.buffer_read = Vec::new();
            self.buffer_write = Vec::new();
            self.e_eff = Vec::new();
            return;
        };
        let need_any = need_read || need_write || need_e_eff;
        if need_any {
            let f32_sz = std::mem::size_of::<f32>();
            let est = Some(0usize)
                .and_then(|acc| if need_read { acc.checked_add(len.checked_mul(f32_sz)?) } else { Some(acc) })
                .and_then(|acc| if need_write { acc.checked_add(len.checked_mul(f32_sz)?) } else { Some(acc) })
                .and_then(|acc| if need_e_eff { acc.checked_add(self.n.checked_mul(f32_sz)?) } else { Some(acc) });
            if !self.check_mode_budget(est, "los búferes de materia") {
                self.buffer_read = Vec::new();
                self.buffer_write = Vec::new();
                self.e_eff = Vec::new();
                return;
            }
        }
        if need_read {
            if self.buffer_read.len() != len {
                self.buffer_read = Vec::new();
                if let Some(v) = util::try_alloc_vec(len, 0.0f32) {
                    self.buffer_read = v;
                } else {
                    self.buffer_write = Vec::new();
                    self.e_eff = Vec::new();
                    self.set_message("Memoria insuficiente para asignar los búferes de materia.");
                    return;
                }
            }
        } else {
            self.buffer_read = Vec::new();
        }
        if need_write {
            if self.buffer_write.len() != len {
                self.buffer_write = Vec::new();
                if let Some(v) = util::try_alloc_vec(len, 0.0f32) {
                    self.buffer_write = v;
                } else {
                    self.buffer_read = Vec::new();
                    self.e_eff = Vec::new();
                    self.set_message("Memoria insuficiente para asignar los búferes de materia.");
                    return;
                }
            }
        } else {
            self.buffer_write = Vec::new();
        }
        if need_e_eff {
            if self.e_eff.len() != self.n {
                self.e_eff = Vec::new();
                if let Some(v) = util::try_alloc_vec(self.n, 0.0f32) {
                    self.e_eff = v;
                } else {
                    self.buffer_read = Vec::new();
                    self.buffer_write = Vec::new();
                    self.set_message("Memoria insuficiente para asignar el búfer E_eff.");
                }
            }
        } else {
            self.e_eff = Vec::new();
        }
    }

    /// Comprueba invariantes de exclusión mutua entre `ActiveEngine`, `ScenarioState` y subsistemas activos (M-13).
    pub(crate) fn check_engine_invariants(&self) -> bool {
        if self.engine != self.compute_engine() {
            return false;
        }
        // `ScenarioState` solo puede contener un escenario autónomo coherente con `self.scenario`.
        let state_ok = match &self.scenario_state {
            ScenarioState::Base => true,
            ScenarioState::Light(_) => self.scenario == 4,
            ScenarioState::Kaplan(_) => self.scenario == 5,
            ScenarioState::WilsonDirac3d(_) => self.scenario == 7,
            ScenarioState::Skyrme(_) => self.scenario == 8,
            ScenarioState::Floquet(_) => self.scenario == 9,
        };
        if !state_ok {
            return false;
        }
        // SM, Higgs independiente, Flavour y Spinor no pueden colisionar con escenarios autónomos 4/5/7/8/9/10.
        if matches!(self.scenario, 4 | 5 | 7 | 8 | 9)
            && (self.sm.active || self.higgs.mode != 0 || self.fl.active || self.sw.active)
        {
            return false;
        }
        // El potencial conforme solo es válido en Dirac 2D sin mezcla de sabores ni espinores 3D.
        if self.conf.kind != 0 && (self.scenario != 2 || self.dim != 2 || self.sw.active || self.fl.active) {
            return false;
        }
        true
    }

    /// Sincroniza `self.engine` tras cualquier cambio de escenario/subsistema y libera búferes ociosos.
    pub(crate) fn sync_engine(&mut self) {
        self.engine = self.compute_engine();
        debug_assert!(self.check_engine_invariants(), "Engine/ScenarioState invariant violated in sync_engine()");
        match self.engine {
            ActiveEngine::Grover => {
                if self.nc == self.nc_max && !matches!(self.scenario, 6 | 7) {
                    self.ensure_matter_buffers(true, true, true);
                } else {
                    self.ensure_matter_buffers(false, false, false);
                    self.release_cap_buffers();
                }
            }
            ActiveEngine::Dirac2d => {
                self.ensure_matter_buffers(true, true, false);
                self.release_cap_buffers();
            }
            ActiveEngine::Flavour | ActiveEngine::Spinor => {
                self.ensure_matter_buffers(true, false, false);
                self.release_cap_buffers();
            }
            ActiveEngine::Higgs
            | ActiveEngine::Light
            | ActiveEngine::Kaplan
            | ActiveEngine::StandardModel
            | ActiveEngine::WilsonDirac3d
            | ActiveEngine::Skyrme
            | ActiveEngine::Floquet
            | ActiveEngine::AnalogStrip
            | ActiveEngine::AnalogBatch => {
                self.ensure_matter_buffers(false, false, false);
                self.release_cap_buffers();
            }
        }
    }

    fn default_capacity_ratio(dim: usize) -> f32 {
        if dim == 3 {
            30.0
        } else {
            20.0
        }
    }

    /// Núcleo interno de `set_scenario`: cuando `init_defaults == false`, omite la inicialización
    /// por defecto de escenarios con configuración propia (6/7) para evitar dobles asignaciones 3D.
    pub(crate) fn set_scenario_core(&mut self, scenario: u32, init_defaults: bool) {
        self.message.clear();
        match scenario {
            1 if self.dim != 2 => {
                self.set_message("El escenario de vórtices es solo 2D: en 3D los vórtices son líneas (§2.7).");
                return;
            }
            4 if self.dim != 2 => {
                self.set_message("El escenario luz es solo 2D (§2.19).");
                return;
            }
            6 if self.dim != 3 => {
                self.set_message("El escenario del modelo estándar es 3D (§2.21).");
                return;
            }
            #[cfg(target_arch = "wasm32")]
            6 if self.n > 65_536 => {
                self.set_message("En WebAssembly el modelo estándar está limitado a 65 536 celdas para evitar agotar memoria.");
                return;
            }
            #[cfg(not(target_arch = "wasm32"))]
            6 if self.n > 64 * 64 * 64 => {
                self.set_message("El modelo estándar de 1 generación está limitado a 64³ celdas.");
                return;
            }
            7 if self.dim != 3 || !self.w.is_multiple_of(2) || !self.h.is_multiple_of(2) || !self.d.is_multiple_of(2) => {
                self.set_message("El motor sin dobladores necesita una malla 3D con lados pares (§2.25).");
                return;
            }
            #[cfg(target_arch = "wasm32")]
            7 if self.n > 262_144 => {
                self.set_message("En WebAssembly el escenario sin dobladores admite hasta 64³ celdas para evitar desbordar memoria.");
                return;
            }
            0..=10 => {}
            _ => {
                self.set_message(&format!("El escenario {scenario} aún no existe en esta versión."));
                return;
            }
        }
        // 1. Limpieza de subsistemas mutuamente excluyentes y liberación previa de búferes ociosos.
        self.reset_scenario_subsystems(scenario);
        // 2. Parámetros físicos y activación de motores de escenario.
        self.configure_scenario_parameters(scenario, init_defaults);
        // 3. Sincronización del motor activo, borrado inicial y valores por defecto opcionales.
        self.finalize_scenario_transition(init_defaults);
    }

    /// Reinicia los subsistemas mutuamente excluyentes y libera memoria ociosa antes de entrar en `scenario`.
    fn reset_scenario_subsystems(&mut self, scenario: u32) {
        let was_sm = self.sm.active;
        let was_higgs = self.higgs.mode != 0;
        self.sm = sm::Sm::new();
        self.higgs = higgs::HiggsField::new();
        self.fl = flavour::Flavour::new();
        self.sw = spinor::SpinorWalk::new();
        if !matches!(scenario, 4 | 5) {
            self.scenario_state = ScenarioState::Base;
        }
        self.an = analog::Analog::new();
        self.bos = bosons::Bosons::new();
        self.batch.release();
        self.autocorr = spectral::AutoCorr::new();
        self.modes = condensate::ModeCapture::new();
        self.dmass = walls::DiracMass::new();
        self.clear_external_gravity();
        self.vort = vortex::VortexState::new();
        self.release_scratch_caches(matches!(scenario, 0 | 1));
        self.conf.clear();
        // Liberar búferes Grover/tope ociosos ANTES de reservar motores autónomos (Light, Kaplan,
        // Spinor 3D/Weyl, SM, Wilson-Dirac 3D, Skyrme, Floquet) para evitar picos OOM en `wasm32`.
        match scenario {
            4..=9 => {
                self.ensure_matter_buffers(false, false, false);
                self.release_cap_buffers();
            }
            2 if self.dim == 3 => {
                self.buffer_write = Vec::new();
                self.e_eff = Vec::new();
                self.release_cap_buffers();
            }
            3 => {
                self.buffer_write = Vec::new();
                self.e_eff = Vec::new();
                self.release_cap_buffers();
            }
            _ => {}
        }
        if was_sm || was_higgs || self.ncol > 1 {
            self.em = em::EmField::new(self.w, self.h, self.d);
            self.ym = yangmills::YmField::new(1, self.dim, 0);
            self.ncol = 1;
        } else {
            self.em.compact = false;
            self.em.has_ext = false;
            self.em.has_j_ext = false;
            self.em.j_ext_omega = 0.0;
            self.em.j_ext_ramp = 0;
            self.em.uniform_e = [0.0; 3];
            self.em.has_absorb = false;
            if self.em.a.is_empty() {
                self.em.rho_ext.clear();
                self.em.j_ext.clear();
                self.em.absorb.clear();
            } else {
                self.em.rho_ext.fill(0.0);
                self.em.j_ext.fill(0.0);
                self.em.absorb.fill(0.0);
            }
            self.em.markers.clear();
            self.em.dp_active = false;
            self.em.dp_eps = 0.0;
            self.em.dp_mass = 0.0;
            self.em.dp_a.clear();
            self.em.dp_e.clear();
            self.em.dp_force.clear();
        }
    }

    /// Configura parámetros base (`nc`, masa, `g`, `e_cap`, `render_mode`) del escenario seleccionado.
    fn configure_scenario_parameters(&mut self, scenario: u32, init_defaults: bool) {
        match scenario {
            0 => {
                self.scenario = 0;
                self.nc = self.nc_max;
                self.set_mass(0.5);
                self.g = 0.1;
                self.e_max = 1.0;
                self.alpha = 0.5;
                self.e_cap = Self::default_capacity_ratio(self.dim) * self.e_max;
                self.render_mode = 0;
            }
            1 => {
                self.scenario = 1;
                self.nc = self.nc_max;
                self.set_mass(0.5);
                self.g = -0.03;
                self.e_max = 1.0;
                self.alpha = 0.0;
                self.e_cap = 0.0;
                self.set_gravity(0, self.grav.gamma);
                self.render_mode = 0;
            }
            2 => {
                self.set_gravity(0, self.grav.gamma);
                self.scenario = 2;
                self.nc = if self.dim == 3 { 4 } else { 2 };
                self.set_mass(0.1);
                self.g = 0.0;
                self.alpha = 0.0;
                self.e_cap = 0.0;
                self.render_mode = 3;
            }
            4 => {
                self.scenario_state = ScenarioState::Light(Box::new(light::Light::new()));
                if !self.light_alloc() {
                    self.scenario_state = ScenarioState::Base;
                    let msg = std::mem::take(&mut self.message);
                    self.configure_scenario_parameters(0, false);
                    self.message = msg;
                    return;
                }
                self.set_gravity(0, self.grav.gamma);
                self.set_em(0, self.em.q as f32, self.em.kappa as f32);
                self.scenario = 4;
                self.nc = 2;
                self.set_mass(0.0);
                self.g = 0.0;
                self.alpha = 0.0;
                self.e_cap = 0.0;
                self.render_mode = 0;
            }
            5 => {
                self.set_gravity(0, self.grav.gamma);
                self.set_em(0, self.em.q as f32, self.em.kappa as f32);
                self.scenario = 5;
                self.nc = self.nc_max;
                self.render_mode = 0;
                let kap = kaplan::Kaplan::new();
                let (l, m0, k, f) = (kap.ls as u32, kap.m0 as f32, kap.k, kap.fixed);
                self.scenario_state = ScenarioState::Kaplan(Box::new(kap));
                if init_defaults {
                    self.set_scenario_kaplan(l, m0, k[0] as f32, k[1] as f32, k[2] as f32, f);
                }
            }
            7 => {
                self.set_gravity(0, self.grav.gamma);
                self.set_em(0, self.em.q as f32, self.em.kappa as f32);
                self.scenario = 7;
                self.nc = 4;
                self.set_mass(0.0);
                self.g = 0.0;
                self.alpha = 0.0;
                self.e_cap = 0.0;
                self.render_mode = 0;
            }
            8 | 9 => {
                self.set_gravity(0, self.grav.gamma);
                self.set_em(0, self.em.q as f32, self.em.kappa as f32);
                self.scenario = scenario;
                self.nc = self.nc_max;
                self.g = 0.0;
                self.alpha = 0.0;
                self.e_cap = 0.0;
                self.render_mode = 0;
            }
            6 => {
                self.set_gravity(0, self.grav.gamma);
                self.scenario = 6;
                self.nc = 2;
                self.set_mass(0.0);
                self.g = 0.0;
                self.alpha = 0.0;
                self.e_cap = 0.0;
                self.render_mode = 0;
            }
            10 => {
                self.set_gravity(0, self.grav.gamma);
                self.set_em(0, self.em.q as f32, self.em.kappa as f32);
                self.scenario = 10;
                self.nc = self.nc_max;
                self.set_mass(if self.dim == 3 { 0.5 } else { 1.4 });
                self.g = if self.dim == 3 { -0.03 } else { -0.00303 };
                self.e_max = 1.0;
                self.alpha = 0.0;
                self.e_cap = 0.0;
                self.render_mode = 0;
            }
            3 => {
                self.set_gravity(0, self.grav.gamma);
                self.scenario = 3;
                self.nc = 2;
                self.set_mass(0.0);
                self.g = 0.0;
                self.alpha = 0.0;
                self.e_cap = 0.0;
                self.render_mode = 3;
            }
            _ => unreachable!(),
        }
        if self.e_cap == 0.0 {
            self.release_cap_buffers();
        }
    }

    /// Activa espinores, sincroniza motor/búferes y opcionalmente inicializa configuraciones por defecto.
    fn finalize_scenario_transition(&mut self, init_defaults: bool) {
        match self.scenario {
            2 if self.dim == 3 => self.sw_activate(4, false),
            3 => self.sw_activate(2, true),
            _ => {}
        }
        if matches!(self.scenario, 6 | 7) {
            // Escenarios autónomos (SM / Wilson-Dirac 3D): no asignar búferes Grover intermedios.
            self.ensure_matter_buffers(false, false, false);
            self.release_cap_buffers();
            self.t = 0;
            self.theta_ref = 0.0;
            self.sol.reset();
        } else {
            self.sync_engine();
            self.clear();
        }
        if init_defaults {
            match self.scenario {
                6 => self.set_scenario_sm(1, true, true, 0.6, 0.4, 0.8),
                7 => self.set_scenario_twd(0.1, 1.0, 0.3, 0.0, false),
                8 => self.skyrme_init(1, 0.2, 5.0),
                9 => {
                    self.floquet_anomalous_init(0, 20, 0.0);
                    self.floquet_inject(0, 11);
                }
                10 => self.set_analog_setup(if self.dim == 3 { 3 } else { 0 }),
                _ => {}
            }
        }
        self.sync_engine();
    }

    /// Libera los cachés pesados de renderizado, solitones y FFT compartidos entre transiciones.
    pub(crate) fn release_scratch_caches(&mut self, keep_fft: bool) {
        self.render_scratch.release();
        self.sol.release_buffers();
        self.spectrum_scratch.release();
        self.cbuf = Vec::new();
        self.em.fft = None;
        self.em.cbuf = Vec::new();
        if !keep_fft {
            self.fft = None;
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Crea el universo. `depth` = 1 ⇒ 2D (4 canales); `depth` > 1 ⇒ 3D (6 canales).
    /// Valores por defecto de §2: α = 0,5 y E_cap = 20·E_max en 2D o 30·E_max en 3D.
    #[wasm_bindgen(constructor)]
    pub fn new(width: usize, height: usize, depth: usize, mass: f32, g: f32, e_max: f32) -> QuantumSpacetimeUniverse {
        let mut w = width.clamp(2, 4096);
        let mut h = height.clamp(1, 4096);
        let mut d = depth.clamp(1, 256);
        // Acotar el volumen total (w * h * d <= MAX_CELLS) con aritmética comprobada para impedir
        // desbordamientos de usize en wasm32 (32 bits) y agotamiento de memoria.
        while w.checked_mul(h).and_then(|wh| wh.checked_mul(d)).is_none_or(|n| n > MAX_CELLS) {
            if d > 1 && d >= h && d >= w {
                d = (d / 2).max(1);
            } else if h >= w && h > 1 {
                h = (h / 2).max(1);
            } else {
                w = (w / 2).max(2);
            }
        }
        let dim = if d > 1 { 3 } else { 2 };
        let nc_max = 2 * dim;
        let n = w * h * d;
        let e_max = util::clamp_finite32(e_max, 1e-6, 1e12, 1.0);
        let mass = util::clamp_finite32(mass, 0.0, std::f32::consts::FRAC_PI_2, 0.5);
        let g = util::clamp_finite32(g, -10.0, 10.0, 0.0);
        let l_min = [w, h, d].into_iter().filter(|&x| x > 1).min().unwrap_or(2);
        let kmax = std::f64::consts::PI * (dim as f64).sqrt();
        let dk = 2.0 * std::f64::consts::PI / l_min as f64;
        let spectrum_len = (kmax / dk).round() as usize + 1;
        let matter_len = n.saturating_mul(2).saturating_mul(nc_max);
        let mut init_msg = String::new();
        let (buffer_read, buffer_write, e_eff, potential, wall, image) = match (
            util::try_alloc_vec(matter_len, 0.0f32),
            util::try_alloc_vec(matter_len, 0.0f32),
            util::try_alloc_vec(n, 0.0f32),
            util::try_alloc_vec(n, 0.0f32),
            util::try_alloc_vec(n, 0u8),
            util::try_alloc_vec(w.saturating_mul(h).saturating_mul(4), 0u8),
        ) {
            (Some(br), Some(bw), Some(ee), Some(pot), Some(wl), Some(img)) => (br, bw, ee, pot, wl, img),
            _ => {
                init_msg = "Memoria insuficiente para asignar los búferes de materia.".to_string();
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            }
        };
        let (spectrum, spectrum_count, spectrum_len) = match (
            util::try_alloc_vec(spectrum_len, 0.0f32),
            util::try_alloc_vec(spectrum_len, 0u32),
        ) {
            (Some(sp), Some(sc)) => (sp, sc, spectrum_len),
            _ => {
                if init_msg.is_empty() {
                    init_msg = "Memoria insuficiente para asignar el espectro de potencias.".to_string();
                }
                (Vec::new(), Vec::new(), 0)
            }
        };
        let radial = util::try_alloc_vec(256, 0.0f64).unwrap_or_default();
        let mut u = QuantumSpacetimeUniverse {
            engine: ActiveEngine::Grover,
            w,
            h,
            d,
            dim,
            nc: nc_max,
            nc_max,
            n,
            mass,
            cos_m: mass.cos(),
            sin_m: mass.sin(),
            g,
            e_max,
            alpha: 0.5,
            e_cap: (Self::default_capacity_ratio(dim) * e_max).clamp(0.0, 1e15),
            buffer_read,
            buffer_write,
            e_eff,
            potential,
            wall,
            has_walls: false,
            has_potential: false,
            cap_stack: std::collections::VecDeque::new(),
            cap_flag: Vec::new(),
            cap_shadow: Vec::new(),
            cap_touched: Vec::new(),
            cap_touched_list: Vec::new(),
            #[cfg(target_arch = "wasm32")]
            cap_max_iters: 8_000,
            #[cfg(not(target_arch = "wasm32"))]
            cap_max_iters: 200_000,
            cap_steps_active: 0,
            cap_last_iters: 0,
            steps_total: 0,
            t: 0,
            theta_ref: 0.0,
            scenario: 0,
            render_mode: 0,
            view: 0,
            slice: d / 2,
            brightness_gamma: 0.5,
            image,
            render_scratch: render::RenderScratch::new(),
            message: init_msg,
            fft: None,
            cbuf: Vec::new(),
            spectrum,
            spectrum_count,
            spectrum_len,
            spectrum_scratch: analysis::SpectrumScratch::new(),
            sol: analysis::SolitonAnalyzer::new(),
            radial,
            grav: gravity::Gravity::new(w, h, d),
            vort: vortex::VortexState::new(),
            em: em::EmField::new(w, h, d),
            autocorr: spectral::AutoCorr::new(),
            ncol: 1,
            ym: yangmills::YmField::new(1, dim, 0),
            ym_dens_max: 0.0,
            higgs: higgs::HiggsField::new(),
            dmass: walls::DiracMass::new(),
            modes: condensate::ModeCapture::new(),
            sw: spinor::SpinorWalk::new(),
            packet_norm: 1.0,
            scenario_state: ScenarioState::Base,
            conf: ConformalPotential::new(),
            fl: flavour::Flavour::new(),
            sm: sm::Sm::new(),
            bos: bosons::Bosons::new(),
            an: analog::Analog::new(),
            batch: BatchLabs::new(),
        };
        let (pixels, _) = u.image.as_chunks_mut::<4>();
        for p in pixels {
            p[3] = 255;
        }
        // La sombra f64 (`cap_shadow`) se reserva perezosamente al dispararse `capacity_pass`.
        u
    }

    /// Un paso de la regla del escenario activo.
    pub fn step(&mut self) {
        self.cap_last_iters = 0;
        debug_assert_eq!(self.engine, self.compute_engine(), "ActiveEngine desynchronized before step()");
        match self.engine {
            ActiveEngine::StandardModel => self.sm_step(),
            ActiveEngine::WilsonDirac3d => self.twd_step_universe(),
            ActiveEngine::Skyrme => {
                // una iteración de L-BFGS por paso: la relajación se ve en vivo
                if self.scenario_state.skyrme().is_some_and(|s| s.active) {
                    self.skyrme_relax(1);
                }
                self.t = self.t.wrapping_add(1);
            }
            ActiveEngine::Floquet => {
                if let Some(flq) = self.scenario_state.floquet_mut() {
                    if flq.active {
                        flq.period();
                    }
                }
                self.t = self.t.wrapping_add(1);
            }
            ActiveEngine::AnalogStrip => {
                // la tira (láser) avanza; el Hawking por lotes y el Unruh no usan la malla
                if self.an.strip.is_some() {
                    self.analog_strip_step();
                } else {
                    self.t = self.t.wrapping_add(1);
                }
            }
            ActiveEngine::AnalogBatch => {
                self.t = self.t.wrapping_add(1);
            }
            ActiveEngine::Higgs => self.higgs_step(),
            ActiveEngine::Flavour => self.flavour_step(),
            ActiveEngine::Kaplan => {
                if let Some(kap) = self.scenario_state.kaplan_mut() {
                    kap.step();
                }
                self.t = self.t.wrapping_add(1);
            }
            ActiveEngine::Light => self.light_step(),
            ActiveEngine::Spinor => {
                self.spinor_step();
                self.after_matter_step();
                if self.autocorr.active {
                    self.autocorr_record();
                }
            }
            ActiveEngine::Dirac2d => {
                if !self.has_matter_read() || self.buffer_write.len() < self.n.saturating_mul(self.stride()) {
                    return;
                }
                if self.ncol > 1 {
                    self.dirac2d_colour_step();
                } else {
                    self.dirac2d_step();
                }
                self.after_matter_step();
                if self.dmass.yukawa == 2 {
                    self.yukawa_step();
                }
                if self.autocorr.active {
                    self.autocorr_record();
                }
            }
            ActiveEngine::Grover => {
                if self.nc != self.nc_max
                    || !self.has_matter_read()
                    || self.buffer_write.len() < self.n.saturating_mul(self.stride())
                    || self.e_eff.len() < self.n
                {
                    return;
                }
                if self.ncol > 1 {
                    if self.nc == 6 {
                        self.grover_colour_step::<6>()
                    } else {
                        self.grover_colour_step::<4>()
                    }
                } else if self.nc == 6 {
                    self.grover_step::<6>()
                } else {
                    self.grover_step::<4>()
                }
                if self.autocorr.active {
                    self.autocorr_record();
                }
            }
        }
        self.steps_total = self.steps_total.saturating_add(1);
    }

    /// Presupuesto síncrono de pasos por llamada a `step_n` en `wasm32`, acotado por
    /// `n_sitios × factor_coste_motor` para evitar bloqueos DoS en el hilo JS/Worker.
    #[cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]
    pub(crate) fn wasm_step_n_cap(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        const MAX_WASM_SITE_OPS: usize = 64_000_000;
        let dim_factor = if self.dim == 3 { 2usize } else { 1usize };
        let substeps = self.em.substeps.max(1) as usize;
        let grav_cost = match self.grav.mode {
            1 => 6usize,
            2 => 8usize,
            _ => 0usize,
        }
        .saturating_add(if self.grav.exp_on { 2usize } else { 0usize });
        let em_cost = if self.em.mode == 2 {
            substeps.saturating_mul(if self.ncol > 1 { 4 } else { 2 })
        } else {
            0usize
        };
        let cap_cost = if self.e_cap > 0.0 { 4usize } else { 0usize };
        let (sites, cost_per_site, max_cap) = match self.engine {
            ActiveEngine::Floquet => {
                let l = self.scenario_state.floquet().map(|f| f.l).unwrap_or(1).max(1);
                let cap = (50_000_000usize / l.saturating_mul(l).max(1)).clamp(1, 50_000) as u32;
                return n.min(cap);
            }
            ActiveEngine::Skyrme => {
                let s = self
                    .scenario_state
                    .skyrme()
                    .map(|sk| sk.n.saturating_mul(sk.n).saturating_mul(sk.n))
                    .unwrap_or(self.n)
                    .max(1);
                // Cada paso en Skyrme evalúa gradiente 3D + L-BFGS sobre sky.n³: acotar ≤ 200.
                (s, 8usize, 200usize)
            }
            ActiveEngine::AnalogStrip => {
                let s = self.an.strip.as_ref().map(|st| st.w).unwrap_or(self.n).max(1);
                (s, 1usize, 50_000usize)
            }
            ActiveEngine::Kaplan => {
                let s = self.scenario_state.kaplan().map(|k| k.ls).unwrap_or(self.n).max(1);
                (s, 1usize, 50_000usize)
            }
            ActiveEngine::StandardModel => {
                let sm_ng = self.sm.ng.max(1);
                let sm_col = if self.sm.colour_dynamic { 2usize } else { 1usize };
                (
                    self.n.max(1),
                    8usize.saturating_mul(sm_ng).saturating_mul(sm_col).saturating_mul(substeps),
                    50_000usize,
                )
            }
            ActiveEngine::Higgs => (self.n.max(1), 4usize.saturating_mul(substeps), 50_000usize),
            ActiveEngine::WilsonDirac3d => (self.n.max(1), 4usize, 50_000usize),
            ActiveEngine::Spinor => {
                let ns_factor = (self.sw.ns / 2).max(1);
                let parts_factor = 1usize.saturating_add(self.sw.parts.len());
                let sw_base = ns_factor
                    .saturating_mul(self.ncol.max(1))
                    .saturating_mul(parts_factor);
                (
                    self.n.max(1),
                    sw_base.saturating_add(grav_cost).saturating_add(em_cost),
                    50_000usize,
                )
            }
            ActiveEngine::Grover => (
                self.n.max(1),
                self.ncol
                    .max(1)
                    .saturating_mul(dim_factor)
                    .saturating_add(grav_cost)
                    .saturating_add(em_cost)
                    .saturating_add(cap_cost),
                50_000usize,
            ),
            ActiveEngine::Dirac2d => (
                self.n.max(1),
                self.ncol.max(1).saturating_add(grav_cost).saturating_add(em_cost),
                50_000usize,
            ),
            ActiveEngine::Flavour => (
                self.n.max(1),
                self.fl
                    .nf
                    .max(1)
                    .saturating_mul(self.ncol.max(1))
                    .saturating_add(grav_cost)
                    .saturating_add(em_cost),
                50_000usize,
            ),
            ActiveEngine::Light | ActiveEngine::AnalogBatch => {
                (self.n.max(1), 1usize, 50_000usize)
            }
        };
        let work_per_step = sites.saturating_mul(cost_per_site).max(1);
        let cap = (MAX_WASM_SITE_OPS / work_per_step).clamp(1, max_cap) as u32;
        n.min(cap)
    }

    /// Varios pasos por frame en una sola llamada JS → wasm.
    /// Devuelve el número real de pasos ejecutados tras aplicar la cota de seguridad por llamada.
    pub fn step_n(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        #[cfg(target_arch = "wasm32")]
        let n = self.wasm_step_n_cap(n);
        #[cfg(not(target_arch = "wasm32"))]
        let n = if self.engine == ActiveEngine::Floquet {
            n.min(50_000)
        } else {
            n.min(100_000)
        };
        // En Skyrme, agrupar las iteraciones en `skyrme_relax` evita recalcular `refresh_density()`
        // en cada subpaso intermedio de `step_n`.
        if self.engine == ActiveEngine::Skyrme {
            debug_assert_eq!(self.engine, self.compute_engine(), "ActiveEngine desynchronized before step_n(Skyrme)");
            if self.scenario_state.skyrme().is_some_and(|s| s.active) {
                let mut rem = n;
                while rem > 0 {
                    let batch = rem.min(2000);
                    self.skyrme_relax(batch);
                    rem -= batch;
                }
            }
            self.t = self.t.wrapping_add(n);
            self.steps_total = self.steps_total.saturating_add(n as u64);
            return n;
        }
        // con el motor de espinores, la copia en f32 para el render se hace una vez al final
        // (salvo si la autocorrelación o la gravedad dinámica necesitan la densidad paso a paso).
        let defer = self.sw.active && !self.autocorr.active && self.grav.mode == 0;
        self.sw.defer_mirror = defer;
        let mut done = 0u32;
        #[cfg(target_arch = "wasm32")]
        let mut cap_iters_acc = 0u32;
        for _ in 0..n {
            self.step();
            done += 1;
            #[cfg(target_arch = "wasm32")]
            if self.engine == ActiveEngine::Grover
                && self.ncol == 1
                && self.e_cap > 0.0
                && self.cap_last_iters > 0
            {
                cap_iters_acc = cap_iters_acc.saturating_add(self.cap_last_iters);
                if self.cap_last_iters as usize >= self.cap_max_iters.min(8_000) || cap_iters_acc >= 16_000 {
                    break;
                }
            }
        }
        if defer {
            self.sw.defer_mirror = false;
            self.sw_mirror();
        }
        done
    }

    /// Último mensaje de aviso o rechazo (por ejemplo, de `set_scenario`).
    pub fn last_message(&self) -> String {
        self.message.clone()
    }

    /// Devuelve y limpia el último mensaje de aviso para evitar falsos positivos en llamadas posteriores.
    pub fn take_message(&mut self) -> String {
        std::mem::take(&mut self.message)
    }

    /// Libera los búferes temporales de los laboratorios por lotes (útil para instancias persistentes como `S.plU`).
    pub fn reset_lab_buffers(&mut self) {
        self.batch.release();
        self.bos = bosons::Bosons::new();
        if self.scenario != 10 {
            self.an = analog::Analog::new();
        } else {
            self.an.job = None;
        }
        self.modes = condensate::ModeCapture::new();
        self.autocorr = spectral::AutoCorr::new();
        self.release_cap_buffers();
        self.release_scratch_caches(false);
        fftn::clear_planner_cache();
        self.grav.gbuf = Vec::new();
        if self.grav.mode == 0 && !self.grav.has_ext {
            self.grav.poisson_kernel = Vec::new();
        }
        self.sync_engine();
    }

    // ------------------------------------------------------------------ parámetros

    pub fn set_mass(&mut self, m: f32) {
        if !m.is_finite() {
            return;
        }
        self.mass = m.clamp(0.0, std::f32::consts::FRAC_PI_2);
        self.cos_m = self.mass.cos();
        self.sin_m = self.mass.sin();
        // con el potencial conforme, m₀ es la masa del slider: m(r) = m₀·Ω(r) se recalcula
        if self.conf.kind != 0 && self.scenario == 2 && self.dim == 2 && !self.sw.active && !self.fl.active {
            let (k, a, p, w) = (self.conf.kind, self.conf.amp, self.conf.pos, self.conf.width);
            self.set_conformal_potential(k, a as f32, p[0] as f32, p[1] as f32, w as f32);
        }
    }

    pub fn set_g(&mut self, g: f32) {
        if g.is_finite() {
            self.g = g.clamp(-10.0, 10.0);
        }
    }

    pub fn set_e_max(&mut self, e_max: f32) {
        if e_max.is_finite() {
            self.e_max = e_max.clamp(1e-6, 1e12);
        }
    }

    /// α ∈ [0, 1]: peso de la energía de los vecinos en la vibración de cada cuanto (§2.2).
    pub fn set_neighbor_coupling(&mut self, alpha: f32) {
        if alpha.is_finite() {
            self.alpha = alpha.clamp(0.0, 1.0);
        }
    }

    /// Tope absoluto E_cap (§2.5); 0 = sin tope.
    pub fn set_capacity(&mut self, e_cap: f32) {
        self.message.clear();
        if !e_cap.is_finite() {
            return;
        }
        if self.ncol > 1 {
            // §2.5: el reparto por reescalado no es compatible con la ley de Gauss no abeliana.
            self.set_message("Con SU(N) el tope está desactivado: ninguna corriente en los enlaces compensa el reparto (§2.5).");
            return;
        }
        self.e_cap = e_cap.clamp(0.0, 1e15);
        if self.e_cap == 0.0 {
            self.release_cap_buffers();
        }
    }

    /// Fracción de los pasos en que actuó el tope desde el último `reset_capacity_stats`.
    pub fn capacity_activity(&self) -> f64 {
        if self.steps_total == 0 {
            0.0
        } else {
            self.cap_steps_active as f64 / self.steps_total as f64
        }
    }

    /// Iteraciones de reparto del último paso en que actuó el tope.
    pub fn capacity_last_iterations(&self) -> u32 {
        self.cap_last_iters
    }

    pub fn mass(&self) -> f32 {
        self.mass
    }
    pub fn g(&self) -> f32 {
        self.g
    }
    pub fn e_max(&self) -> f32 {
        self.e_max
    }
    pub fn alpha(&self) -> f32 {
        self.alpha
    }
    pub fn capacity(&self) -> f32 {
        self.e_cap
    }

    /// m\* = dim·tan(m), la masa efectiva del fondo de la banda focalizante.
    pub fn effective_mass(&self) -> f64 {
        self.band_mass()
    }

    /// Selecciona el escenario: 0 = materia (defecto), 1 = vórtices (§2.7, solo 2D),
    /// 2 = Dirac (§2.8, 2D con 2 componentes), 3 = Weyl, 4 = luz, 5 = Kaplan, 6 = modelo estándar. Reconfigura n_c, la moneda y los valores por
    /// defecto, y limpia el campo. Los escenarios que aún no existen se rechazan con un mensaje.
    pub fn set_scenario(&mut self, scenario: u32) {
        self.set_scenario_core(scenario, true);
    }

    /// Cambia el escenario sin ejecutar la semilla 3D por defecto de los escenarios autónomos
    /// (5–10), evitando dobles asignaciones cuando el llamador siembra su propia configuración.
    pub fn set_scenario_bare(&mut self, scenario: u32) {
        self.set_scenario_core(scenario, false);
    }

    pub fn scenario(&self) -> u32 {
        self.scenario
    }

    // ------------------------------------------------------------------ geometría y estado

    pub fn width(&self) -> usize {
        self.w
    }
    pub fn height(&self) -> usize {
        self.h
    }
    pub fn depth(&self) -> usize {
        self.d
    }
    pub fn dim(&self) -> u32 {
        self.dim as u32
    }
    pub fn channels(&self) -> u32 {
        self.nc as u32
    }
    pub fn time_step(&self) -> u32 {
        self.t
    }

    /// Pone el campo a cero; conserva barreras y muros.
    pub fn clear(&mut self) {
        self.engine = self.compute_engine();
        self.clear_base_matter_and_stats();
        self.clear_active_engine_state();
        self.clear_dynamic_gravity_and_resync_gauss();
    }

    fn clear_base_matter_and_stats(&mut self) {
        self.buffer_read.iter_mut().for_each(|v| *v = 0.0);
        self.buffer_write.iter_mut().for_each(|v| *v = 0.0);
        self.e_eff.iter_mut().for_each(|v| *v = 0.0);
        self.t = 0;
        self.theta_ref = 0.0;
        self.sol.reset();
        self.vort.count = 0;
        self.vort.charge = 0;
        self.vort.imprinted = 0;
        self.reset_capacity_stats();
        self.autocorr.active = false;
        self.autocorr.count = 0;
        self.autocorr.spec_count = 0;
        self.autocorr.bins = 0;
        self.autocorr.psi0.clear();
        self.modes.frames.clear();
        self.bos.rec_chalf.clear();
        self.bos.rec_phi.clear();
        self.bos.rec_amp.clear();
    }

    fn clear_active_engine_state(&mut self) {
        match self.engine {
            ActiveEngine::Spinor => self.sw_clear(),
            ActiveEngine::StandardModel => {
                self.sm.psi.iter_mut().for_each(|v| *v = 0.0);
            }
            ActiveEngine::WilsonDirac3d => {
                if let Some(twd) = self.scenario_state.twd_mut() {
                    twd.psi.iter_mut().for_each(|v| *v = rustfft::num_complex::Complex::new(0.0, 0.0));
                    twd.e.iter_mut().for_each(|v| *v = 0.0);
                    twd.a.iter_mut().for_each(|v| *v = 0.0);
                    twd.g_ref.iter_mut().for_each(|v| *v = 0.0);
                }
            }
            ActiveEngine::Flavour => {
                self.fl.psi.iter_mut().for_each(|v| *v = rustfft::num_complex::Complex::new(0.0, 0.0));
                if self.fl.norms.len() != 3 {
                    self.fl.norms.resize(3, 0.0);
                }
                self.fl.norms.fill(0.0);
            }
            ActiveEngine::Light => {
                if let Some(light) = self.scenario_state.light_mut() {
                    for v in light.psi.iter_mut() {
                        *v = rustfft::num_complex::Complex::new(0.0, 0.0);
                    }
                    light.tracking = false;
                    light.rounds = 0;
                    light.flrw_reset();
                }
            }
            ActiveEngine::Kaplan => {
                if let Some(kap) = self.scenario_state.kaplan_mut() {
                    for v in kap.psi.iter_mut() {
                        *v = rustfft::num_complex::Complex::new(0.0, 0.0);
                    }
                    kap.t = 0;
                    kap.psi0.clear();
                    kap.autocorr.clear();
                }
            }
            ActiveEngine::Skyrme => {
                if let Some(sky) = self.scenario_state.skyrme_mut() {
                    if sky.active {
                        let (chunks, _) = sky.psi.as_chunks_mut::<4>();
                        for chunk in chunks {
                            *chunk = [1.0, 0.0, 0.0, 0.0];
                        }
                        sky.dens.fill(0.0);
                        sky.lbfgs = None;
                        sky.energy = 0.0;
                    }
                }
            }
            ActiveEngine::Floquet => {
                if let Some(flq) = self.scenario_state.floquet_mut() {
                    if flq.active {
                        for v in flq.psi.iter_mut() {
                            *v = rustfft::num_complex::Complex::new(0.0, 0.0);
                        }
                    }
                }
            }
            ActiveEngine::AnalogStrip | ActiveEngine::AnalogBatch => {
                if let Some(st) = self.an.strip.as_mut() {
                    st.hist.clear();
                    st.hist_rows = 0;
                }
                self.an.map.clear();
                self.an.map_n = 0;
            }
            ActiveEngine::Higgs => {
                self.higgs.pi.fill(0.0);
                let v = self.higgs.v;
                match self.higgs.mode {
                    1 if self.higgs.phi.len() >= 2 * self.n => {
                        self.higgs.phi.fill(0.0);
                        for i in 0..self.n {
                            self.higgs.phi[2 * i] = v;
                        }
                    }
                    2 if self.higgs.phi.len() >= 4 * self.n => {
                        self.higgs.phi.fill(0.0);
                        for i in 0..self.n {
                            self.higgs.phi[4 * i + 2] = v;
                        }
                    }
                    3 if self.higgs.phi.len() >= 3 * self.n => {
                        self.higgs.phi.fill(0.0);
                        for i in 0..self.n {
                            self.higgs.phi[3 * i + 2] = v;
                        }
                    }
                    _ => {}
                }
            }
            ActiveEngine::Grover | ActiveEngine::Dirac2d => {
                if self.scenario == 10 {
                    if let Some(st) = self.an.strip.as_mut() {
                        st.hist.clear();
                        st.hist_rows = 0;
                    }
                    self.an.map.clear();
                    self.an.map_n = 0;
                }
            }
        }
    }

    fn clear_dynamic_gravity_and_resync_gauss(&mut self) {
        // Limpiar campos dinámicos de gravedad (evita ondas gravitatorias fantasma tras borrar la materia)
        if self.grav.mode != 0 {
            self.grav.phi.fill(0.0);
            self.grav.phi_prev.fill(0.0);
            self.grav.phi_min = 0.0;
            self.grav.phi_max = 0.0;
            if self.grav.exp_on {
                self.grav.exp_a = 1.0;
                self.grav.exp_tau = 0.0;
                self.grav.exp_stopped = false;
            }
            self.update_phi_minmax();
        }
        // Resincronizar campos eléctricos y referencias de Gauss con la materia borrada
        match self.engine {
            ActiveEngine::StandardModel => {
                if self.em.e.len() >= self.dim * self.n && self.ym.e.len() >= self.dim * self.n * self.ym.ng {
                    self.sm_store_gauss_ref();
                }
            }
            ActiveEngine::Higgs => self.higgs_store_gauss_ref(),
            _ if self.em.mode == 2 => {
                if self.ncol > 1 {
                    if self.ym.e.len() >= self.dim * self.n * self.ym.ng {
                        self.ym_init_gauss();
                    }
                } else if self.em.e.len() >= self.dim * self.n {
                    self.em_init_gauss();
                }
            }
            _ => {}
        }
    }

    /// V = 0 y sin muros.
    pub fn clear_barriers(&mut self) {
        self.has_potential = false;
        self.potential.iter_mut().for_each(|v| *v = 0.0);
        self.wall.iter_mut().for_each(|v| *v = 0);
        self.has_walls = false;
    }

    // ------------------------------------------------------------------ vista

    /// 0 = fase, 1 = dirección del flujo, 2 = potencial gravitatorio Φ, 3 = espín (Dirac),
    /// 4 = campo gauge (U(1): B en rojo/azul; SU(N): energía eléctrica en cian y magnética en
    /// magenta), 5 = carga de color (SU(N)), 6 = Higgs (1 − |φ|/v con B encima).
    pub fn set_render_mode(&mut self, mode: u32) {
        self.render_mode = match mode {
            0..=6 => mode,
            _ => 0,
        };
    }

    /// Solo 3D: 0 = MIP a lo largo de z, 1 = corte z = slice, 2 = volumétrica (la dibuja JS).
    /// En 2D (`dim == 2`) se fija siempre a `0` para impedir que `view == 2` congele `self.image`.
    pub fn set_view(&mut self, view: u32, slice: u32) {
        self.view = if self.dim == 2 { 0 } else { view.min(2) };
        self.slice = (slice as usize).min(self.d - 1);
    }

    pub fn get_image_ptr(&self) -> *const u8 {
        self.image.as_ptr()
    }

    /// Longitud en bytes del búfer RGBA (`4 * width * height`).
    pub fn get_image_len(&self) -> u32 {
        self.image.len() as u32
    }

    pub fn reset_capacity_stats(&mut self) {
        self.cap_steps_active = 0;
        self.cap_last_iters = 0;
        self.steps_total = 0;
    }

    /// Puntero al búfer volumétrico 3D `E_eff` (`f32`, rellenado cuando `dim == 3 && view == 2`).
    pub fn e_eff_ptr(&self) -> *const f32 {
        self.e_eff.as_ptr()
    }

    /// Longitud en elementos `f32` de `e_eff` (`width * height * depth` cuando está asignado).
    pub fn e_eff_len(&self) -> u32 {
        self.e_eff.len() as u32
    }
}
