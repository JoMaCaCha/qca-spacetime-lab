//! Máquina de estados finita (FSM) de escenarios y asignación exclusiva de búferes.
//!
//! Centraliza la determinación del motor activo (`ActiveEngine`), la comprobación de invariantes
//! de exclusión mutua (`ScenarioState`), la liberación previa de búferes ociosos antes de reservar
//! motores autónomos (evitando picos OOM en `wasm32`) y las transiciones `set_scenario` / `set_scenario_bare`.

use crate::{
    analog, bosons, condensate, em, flavour, higgs, kaplan, light, sm, spectral, spinor, util,
    vortex, walls, yangmills, ActiveEngine, QuantumSpacetimeUniverse, ScenarioState,
};
use wasm_bindgen::prelude::*;

impl QuantumSpacetimeUniverse {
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
        let need_pot_recover = need_read && self.potential.len() < self.n;
        let need_wall_recover = need_read && self.wall.len() < self.n;
        if need_any {
            let f32_sz = std::mem::size_of::<f32>();
            let est = Some(0usize)
                .and_then(|acc| if need_read { acc.checked_add(len.checked_mul(f32_sz)?) } else { Some(acc) })
                .and_then(|acc| if need_write { acc.checked_add(len.checked_mul(f32_sz)?) } else { Some(acc) })
                .and_then(|acc| if need_e_eff { acc.checked_add(self.n.checked_mul(f32_sz)?) } else { Some(acc) })
                .and_then(|acc| if need_pot_recover { acc.checked_add(self.n.checked_mul(f32_sz)?) } else { Some(acc) })
                .and_then(|acc| if need_wall_recover { acc.checked_add(self.n) } else { Some(acc) });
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
        // Si `new()` sufrió un fallo OOM inicial dejando vacíos `potential`/`wall`, recuperarlos
        // aquí al restaurar los búferes de materia (p. ej. tras `set_scenario(0)`).
        if need_pot_recover {
            let _ = self.ensure_potential_buffer();
        }
        if need_wall_recover {
            let _ = self.ensure_wall_buffer();
        }
    }

    /// Reasigna perezosamente `self.potential` tras un fallo OOM inicial en `new()`.
    pub(crate) fn ensure_potential_buffer(&mut self) -> bool {
        if self.potential.len() >= self.n {
            return true;
        }
        if let Some(v) = util::try_alloc_vec(self.n, 0.0f32) {
            self.potential = v;
            true
        } else {
            self.set_message("Memoria insuficiente para asignar el búfer de potencial.");
            false
        }
    }

    /// Reasigna perezosamente `self.wall` tras un fallo OOM inicial en `new()`.
    pub(crate) fn ensure_wall_buffer(&mut self) -> bool {
        if self.wall.len() >= self.n {
            return true;
        }
        if let Some(v) = util::try_alloc_vec(self.n, 0u8) {
            self.wall = v;
            true
        } else {
            self.set_message("Memoria insuficiente para asignar el búfer de muros.");
            false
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
        if matches!(self.scenario, 4 | 5 | 7 | 8 | 9 | 10)
            && (self.sm.active || self.higgs.mode != 0 || self.fl.active || self.sw.active)
        {
            return false;
        }
        // Exclusiones mutuas entre motores planos (SM, Flavour, Higgs independiente, Analog).
        if self.sm.active && (self.scenario != 6 || self.dim != 3 || self.fl.active || self.sw.active) {
            return false;
        }
        if self.fl.active && (self.scenario != 2 || self.dim != 2 || self.sw.active || self.higgs.mode != 0 || self.sm.active) {
            return false;
        }
        if self.higgs.mode != 0 && !self.sm.active && (self.scenario != 0 || self.sw.active || self.fl.active) {
            return false;
        }
        if matches!(self.engine, ActiveEngine::AnalogStrip | ActiveEngine::AnalogBatch) && self.scenario != 10 {
            return false;
        }
        // El potencial conforme solo es válido en Dirac 2D sin mezcla de sabores ni espinores 3D.
        if self.conf.kind != 0 && (self.scenario != 2 || self.dim != 2 || self.sw.active || self.fl.active) {
            return false;
        }
        // Dirac 2D nativo opera estrictamente sobre 2 componentes de espinor (stride = 4·ncol).
        if self.engine == ActiveEngine::Dirac2d && self.nc != 2 {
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

    pub(crate) fn default_capacity_ratio(dim: usize) -> f32 {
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
        self.scenario_state = ScenarioState::Base;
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
                self.em.rho_ext = Vec::new();
                self.em.j_ext = Vec::new();
                self.em.absorb = Vec::new();
            } else {
                self.em.rho_ext.fill(0.0);
                self.em.j_ext.fill(0.0);
                self.em.absorb.fill(0.0);
            }
            self.em.markers = Vec::new();
            self.em.dp_active = false;
            self.em.dp_eps = 0.0;
            self.em.dp_mass = 0.0;
            self.em.dp_a = Vec::new();
            self.em.dp_e = Vec::new();
            self.em.dp_force = Vec::new();
        }
    }

    /// Rollback transaccional al escenario base 0 preservando `self.message`, desmontando
    /// subsistemas autónomos y restaurando parámetros y búferes de materia (P1-4).
    pub(crate) fn rollback_to_scenario_zero(&mut self) {
        let msg = std::mem::take(&mut self.message);
        self.scenario_state = ScenarioState::Base;
        self.sm = sm::Sm::new();
        self.sw = spinor::SpinorWalk::new();
        self.higgs = higgs::HiggsField::new();
        self.fl = flavour::Flavour::new();
        self.an = analog::Analog::new();
        self.ym = yangmills::YmField::new(1, self.dim, 0);
        self.em = em::EmField::new(self.w, self.h, self.d);
        self.ncol = 1;
        self.configure_scenario_parameters(0, false);
        self.sync_engine();
        if !msg.is_empty() {
            self.message = msg;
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
                // Liberar gravedad y EM ANTES de reservar Light (~144 MiB en wasm32) para reducir el pico RAM.
                self.set_gravity(0, self.grav.gamma);
                self.set_em(0, self.em.q as f32, self.em.kappa as f32);
                self.scenario_state = ScenarioState::Light(Box::new(light::Light::new()));
                if !self.light_alloc() {
                    self.rollback_to_scenario_zero();
                    return;
                }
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
                self.e_cap = 0.0;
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
                self.set_em(0, self.em.q as f32, self.em.kappa as f32);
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
        let sw_ok = match self.scenario {
            2 if self.dim == 3 => self.sw_activate(4, false),
            3 => self.sw_activate(2, true),
            _ => true,
        };
        if !sw_ok {
            self.rollback_to_scenario_zero();
            return;
        }
        if matches!(self.scenario, 6 | 7) {
            // Escenarios autónomos (SM / Wilson-Dirac 3D): no asignar búferes Grover intermedios.
            self.ensure_matter_buffers(false, false, false);
            self.release_cap_buffers();
            self.reset_capacity_stats();
            self.t = 0;
            self.theta_ref = 0.0;
            self.sol.reset();
        } else if init_defaults && matches!(self.scenario, 8..=10) {
            // Escenarios 8..=10 con semilla por defecto: evitar `sync_engine()` intermedio destructivo
            // (p. ej. liberar ~100 MiB de materia en 3D para escenario 10 y reasignarlos en `set_analog_setup(3)`).
            self.reset_capacity_stats();
            self.t = 0;
            self.theta_ref = 0.0;
            self.sol.reset();
        } else {
            self.sync_engine();
            self.clear();
        }
        if init_defaults {
            let init_ok = match self.scenario {
                6 => self.set_scenario_sm_inner(1, true, true, 0.6, 0.4, 0.8),
                7 => self.set_scenario_twd(0.1, 1.0, 0.3, 0.0, false),
                8 => self.skyrme_init_inner(1, 0.2, 5.0),
                9 => {
                    let ok = self.floquet_anomalous_init_inner(0, 20, 0.0);
                    if ok {
                        self.floquet_inject(0, 11);
                    }
                    ok
                }
                10 => {
                    self.set_analog_setup(if self.dim == 3 { 3 } else { 0 });
                    true
                }
                _ => true,
            };
            if !init_ok {
                self.rollback_to_scenario_zero();
                return;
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
        self.em.cbuf = Vec::new();
        if !keep_fft {
            self.fft = None;
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Selecciona el escenario: 0 = materia (defecto), 1 = vórtices (§2.7, solo 2D),
    /// 2 = Dirac (§2.8, 2D con 2 componentes), 3 = Weyl, 4 = luz, 5 = Kaplan, 6 = modelo estándar.
    /// Reconfigura n_c, la moneda y los valores por defecto, y limpia el campo.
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
}
