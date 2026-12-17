//! Inicialización del escenario Modelo Estándar, matrices Yukawa, CKM, paquetes y residuos de Gauss.

use super::spectrum::sm_helicity_spinor;
use super::{random_unitary, HopLink, Sm, SmHopScratch, FIELDS, NGF, SPECIES};
use crate::linalg::{complete_complex_isometry, orthonormalize_columns};
use crate::rng::SplitMix64;
use crate::spinor::cx;
use crate::sun::{Mat, C};
use crate::yangmills::YmField;
use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.21 (escenario 6): 1 o 3 generaciones (L, e_R y, con `quarks`, Q_L, u_R y d_R) más el doblete
    /// de Higgs, con SU(3) (dinámico si `colour_dynamic`), SU(2) con g y U(1)_Y con g′. Valores por
    /// defecto de §3.19: λ = 0,02, v = 1, κ = 0,25, s = 2 y Yukawas 0,4, 0,3 y 0,5. 3D.
    pub fn set_scenario_sm(&mut self, generations: u32, quarks: bool, colour_dynamic: bool, g: f32, g_prime: f32, g_s: f32) {
        let _ = self.set_scenario_sm_inner(generations, quarks, colour_dynamic, g, g_prime, g_s);
    }
}

impl QuantumSpacetimeUniverse {
    pub(crate) fn set_scenario_sm_inner(
        &mut self,
        generations: u32,
        quarks: bool,
        colour_dynamic: bool,
        g: f32,
        g_prime: f32,
        g_s: f32,
    ) -> bool {
        self.message.clear();
        if self.dim != 3 {
            self.set_message("El escenario del modelo estándar es 3D.");
            return false;
        }
        if generations >= 3 && self.n > 24 * 24 * 24 {
            self.set_message("Con tres generaciones la malla está limitada a 24³ (§2.22).");
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        if self.n > 65_536 {
            self.set_message("En WebAssembly el modelo estándar está limitado a 65 536 celdas para evitar agotar memoria.");
            return false;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.n > 64 * 64 * 64 {
            self.set_message("El modelo estándar de 1 generación está limitado a 64³ celdas.");
            return false;
        }
        let g = crate::util::clamp_finite(g as f64, -10.0, 10.0, 0.6);
        let g_prime = crate::util::clamp_finite(g_prime as f64, -10.0, 10.0, 0.4);
        let g_s = crate::util::clamp_finite(g_s as f64, -10.0, 10.0, 0.8);
        let n = self.n;
        let ng = if generations >= 3 { 3 } else { 1 };
        let f64_sz = std::mem::size_of::<f64>();
        let est_sm = (|| -> Option<usize> {
            let ferm = 4usize.checked_mul(NGF)?.checked_mul(ng)?.checked_mul(n)?.checked_mul(f64_sz)?;
            let links = self.dim.checked_mul(n)?;
            let ym2 = links.checked_mul(2 * 4 + 3 + 3)?.checked_mul(f64_sz)?;
            let ym3 = if quarks && colour_dynamic {
                links
                    .checked_mul(2 * 9 + 8 + 8)?
                    .checked_add(n.checked_mul(8)?)? // g3_ref (P1-6)
                    .checked_mul(f64_sz)?
            } else {
                0
            };
            let higgs = self.estimate_higgs_bytes(4)?;
            let em = links.checked_mul(6)?.checked_add(n.checked_mul(2)?)?.checked_mul(f64_sz)?;
            let hop_sz = std::mem::size_of::<HopLink>();
            let scratch_elems = 2usize
                .checked_mul(self.w)?
                .checked_add(if self.dim == 3 {
                    self.w.checked_mul(self.h)?.checked_mul(if self.d > 1 { 2 } else { 1 })?
                } else {
                    0
                })?;
            let hop_scratch = scratch_elems.checked_mul(hop_sz)?;
            ferm.checked_add(ym2)?
                .checked_add(ym3)?
                .checked_add(higgs)?
                .checked_add(em)?
                .checked_add(hop_scratch)
        })();
        if !self.check_mode_budget(est_sm, "el Modelo Estándar") {
            return false;
        }
        let Some(psi_len) = n.checked_mul(2 * NGF).and_then(|v| v.checked_mul(ng)) else {
            self.set_message("Dimensiones del Modelo Estándar fuera de rango.");
            return false;
        };
        // Reservar todos los búferes pesados (incluido `hop_scratch` y `g3_ref`) de forma falible
        // ANTES de desmontar el escenario activo para garantizar atomicidad ante OOM (P1-6).
        let ym3_cells = if quarks && colour_dynamic { n } else { 0 };
        let g3_len = if quarks && colour_dynamic { n.checked_mul(8) } else { Some(0) };
        let (Some(psi), Some(tmp), Some(ym3), Some(ym2), Some(hop_scratch), Some(g3_ref)) = (
            crate::util::try_alloc_vec(psi_len, 0.0f64),
            crate::util::try_alloc_vec(psi_len, 0.0f64),
            YmField::try_new_minimal(3, self.dim, ym3_cells),
            YmField::try_new_minimal(2, self.dim, n),
            SmHopScratch::try_new(self.w, self.h, self.d),
            g3_len.and_then(|len| crate::util::try_alloc_vec(len, 0.0f64)),
        ) else {
            self.set_message("Memoria insuficiente para los campos del Modelo Estándar.");
            return false;
        };
        if self.scenario != 6 {
            // los ajustes comunes del escenario sin asignar el SM por defecto dos veces
            self.set_scenario_core(6, false);
        }
        self.scenario = 6;
        self.nc = 2;
        let mut sm = Sm::new();
        sm.ng = ng;
        sm.quarks = quarks;
        sm.colour_dynamic = colour_dynamic;
        sm.g = g;
        sm.gp = g_prime;
        sm.gs = g_s;
        sm.psi = psi;
        sm.tmp = tmp;
        // el campo de SU(3) solo se reserva con color dinámico y en forma mínima (sin búferes duplicados)
        sm.ym3 = ym3;
        sm.g3_ref = g3_ref;
        sm.hop_scratch = hop_scratch;
        sm.active = true;
        sm.rebuild();
        self.sm = sm;
        // bosones: el doblete de §2.12 sobre SU(2) (ym, reserva mínima) y U(1)_Y (em)
        self.ncol = 1;
        self.ym = ym2;
        self.em = crate::em::EmField::new(self.w, self.h, self.d);
        if !self.ensure_em_buffers() {
            self.rollback_to_scenario_zero();
            return false;
        }
        self.em.mode = 2;
        self.em.kappa = 0.25;
        self.higgs.g = g;
        self.higgs.gp = g_prime;
        self.em.q = 0.5 * g_prime;
        self.em.invalidate_phases();
        self.higgs.v = 1.0;
        self.higgs.lambda = 0.02;
        self.higgs.mode = 2;
        // Asegura estabilidad CFL para cualquier (g, g') ∈ [-10, 10] manteniendo s = 2 y κ = 0.25
        // en todo el régimen estándar (g² + g'² ≤ 97.6) y subiendo `substeps` si el acoplamiento es extremo.
        let mass_coeff = 0.125 * (g * g + g_prime * g_prime) * self.higgs.v * self.higgs.v;
        let req_s2 = (self.em.kappa * (self.dim as f64 + mass_coeff)) / 0.95;
        self.em.substeps = req_s2.sqrt().ceil().clamp(2.0, 16.0) as u32;
        self.higgs_enforce_cfl();
        if !self.higgs_alloc(4) {
            self.rollback_to_scenario_zero();
            return false;
        }
        for i in 0..n {
            self.higgs.phi[4 * i + 2] = 1.0;
        }
        let yv = [0.4, 0.3, 0.5];
        for (sec, &yv_s) in yv.iter().enumerate() {
            let mut y = vec![cx(0.0, 0.0); ng * ng];
            for k in 0..ng {
                y[k * ng + k] = cx(yv_s, 0.0);
            }
            self.sm_set_sector(sec, y);
        }
        self.sm_refresh_ckm();
        self.t = 0;
        self.render_mode = 0;
        self.sm_store_gauss_ref();
        self.sync_engine();
        true
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {

    /// Yukawas (masas y·v en el vacío): en cada generación los mismos (0 = sin masa).
    pub fn set_yukawa_sm(&mut self, y_e: f32, y_d: f32, y_u: f32) {
        if !self.sm.active || !(y_e.is_finite() && y_d.is_finite() && y_u.is_finite()) {
            return;
        }
        let ng = self.sm.ng;
        for (sec, yv) in [y_e, y_d, y_u].into_iter().enumerate() {
            let yv = (yv as f64).clamp(-10.0, 10.0);
            let mut y = vec![cx(0.0, 0.0); ng * ng];
            for k in 0..ng {
                y[k * ng + k] = cx(yv, 0.0);
            }
            self.sm_set_sector(sec, y);
        }
        self.sm_refresh_ckm();
        self.sm_refresh_zprime();
    }

    /// §2.22: tres generaciones con matrices de Yukawa complejas 3×3 (18 f32: re, im por filas). Se
    /// guarda su SVD para el paso. Valida los tres sectores por adelantado para evitar actualizaciones parciales.
    pub fn set_yukawa_matrices_sm(&mut self, y_e: &[f32], y_d: &[f32], y_u: &[f32]) {
        self.message.clear();
        if !self.sm.active || self.sm.ng != 3 {
            self.set_message("Las matrices de Yukawa necesitan el escenario 6 con tres generaciones.");
            return;
        }
        let sectors = [y_e, y_d, y_u];
        if sectors.iter().any(|ym| ym.len() < 18 || !ym[..18].iter().all(|v| v.is_finite())) {
            self.set_message("Las matrices de Yukawa deben tener 18 f32 finitos por sector (e, d, u).");
            return;
        }
        for (sec, ym) in sectors.into_iter().enumerate() {
            let y: Vec<C> = (0..9).map(|k| cx(ym[2 * k] as f64, ym[2 * k + 1] as f64)).collect();
            self.sm_set_sector(sec, y);
        }
        self.sm_refresh_ckm();
        self.sm_refresh_zprime();
    }

    /// Matrices de Yukawa aleatorias W·diag(y)·V† con W y V unitarias de la semilla dada y los valores
    /// singulares de §3.20 (e: 0,05, 0,21, 0,43; d: 0,08, 0,17, 0,37; u: 0,11, 0,26, 0,52). Con `real`,
    /// W y V reales (ortogonales): sin fase, J = 0. Devuelve las 54 f32 (e, d, u).
    pub fn random_yukawa_matrices(&self, seed: u32, real: bool) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed as u64 ^ 0x5EED);
        let svs = [[0.05, 0.21, 0.43], [0.08, 0.17, 0.37], [0.11, 0.26, 0.52]];
        let mut out = Vec::with_capacity(54);
        for sv in svs.iter() {
            let mut w = random_unitary(3, &mut rng);
            let mut v = random_unitary(3, &mut rng);
            if real {
                for m in [&mut w, &mut v] {
                    let cols: Vec<Vec<C>> = (0..3).map(|col| (0..3).map(|r| cx(m[r * 3 + col].re, 0.0)).collect()).collect();
                    let ortho = orthonormalize_columns(&cols, 1e-12);
                    let rank = ortho.len().min(3);
                    let mut q = vec![cx(0.0, 0.0); 9];
                    for (col, vec_c) in ortho.iter().enumerate().take(rank) {
                        for (r, &zr) in vec_c.iter().enumerate() {
                            q[r * 3 + col] = zr;
                        }
                    }
                    if rank < 3 {
                        complete_complex_isometry(&mut q, 3, 3, rank);
                    }
                    *m = q;
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for (k, &svk) in sv.iter().enumerate() {
                        s += w[i * 3 + k] * svk * v[j * 3 + k].conj();
                    }
                    out.push(s.re as f32);
                    out.push(s.im as f32);
                }
            }
        }
        out
    }
}

impl QuantumSpacetimeUniverse {
    /// |V| (9 valores, fila mayor) y J, de las SVD de Y_u e Y_d.
    pub fn ckm_ptr(&self) -> *const f64 {
        crate::util::slice_ptr_or_null(&self.sm.ckm)
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    pub fn ckm(&self) -> Vec<f64> {
        self.sm.ckm.clone()
    }

    /// [Im det[Y_u·Y_u†, Y_d·Y_d†], 2·J·Π(Δm²_u)·Π(Δm²_d), Re det (0), J sacado del conmutador
    /// = Im det/(2·Π(Δm²_u)·Π(Δm²_d))].
    pub fn jarlskog_check(&self) -> Vec<f64> {
        if self.sm.ng != 3 {
            return vec![0.0; 4];
        }
        let hm = |y: &[C]| -> Mat {
            let mut m = Mat::zero(3);
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for k in 0..3 {
                        s += y[i * 3 + k] * y[j * 3 + k].conj();
                    }
                    m.set(i, j, s);
                }
            }
            m
        };
        let (a, b) = (hm(&self.sm.ymat[2]), hm(&self.sm.ymat[1]));
        let comm = a.mul(&b).add(&b.mul(&a).scale(cx(-1.0, 0.0)));
        let det = comm.det();
        let pd = |s: &[f64]| (s[2] * s[2] - s[1] * s[1]) * (s[2] * s[2] - s[0] * s[0]) * (s[1] * s[1] - s[0] * s[0]);
        let pp = pd(&self.sm.ys[2]) * pd(&self.sm.ys[1]);
        let j_est = if pp.abs() > 1e-30 { det.im / (2.0 * pp) } else { 0.0 };
        vec![det.im, 2.0 * self.sm.ckm[9] * pp, det.re, j_est]
    }

    /// Autoestados del operador de dos pasos en k (vacío Φ = (0, v), enlaces triviales): por cada uno,
    /// [ε, peso en ν_L, en e (L + R), en u (L + R), en d (L + R)], ordenados por ε.
    pub fn sm_spectrum_weights(&self, kx: f32, ky: f32, kz: f32) -> Vec<f64> {
        if !self.sm.active || !(kx.is_finite() && ky.is_finite() && kz.is_finite()) {
            return Vec::new();
        }
        let e = self.sm_two_step_eigen([kx as f64, ky as f64, kz as f64]);
        let ngf = self.sm_spec_ngf();
        let fields = self.sm_spec_fields();
        // especie de cada amplitud de la celda: 0 = ν, 1 = e, 2 = u, 3 = d
        let mut kind = vec![0usize; ngf * self.sm.ng];
        for g in 0..self.sm.ng {
            for (fi, f) in fields.iter().enumerate() {
                for s in 0..2 {
                    for iso in 0..f.ni {
                        for c in 0..f.nc {
                            let k = match (fi, iso) {
                                (0, 0) => 0,
                                (0, _) | (1, _) => 1,
                                (2, 0) | (3, _) => 2,
                                _ => 3,
                            };
                            kind[g * ngf + f.off + s * f.ni * f.nc + iso * f.nc + c] = k;
                        }
                    }
                }
            }
        }
        let mut rows: Vec<[f64; 5]> = e
            .values
            .iter()
            .zip(&e.vectors)
            .map(|(l, v)| {
                let mut w = [0.0f64; 4];
                for (k, z) in v.iter().enumerate() {
                    w[kind[k]] += z.norm_sqr();
                }
                let tot: f64 = w.iter().sum::<f64>().max(1e-300);
                [-l.arg() / 2.0, w[0] / tot, w[1] / tot, w[2] / tot, w[3] / tot]
            })
            .collect();
        rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
        rows.concat()
    }

    /// §2.21: paquete gaussiano de una especie (0 = ν_L, 1 = e_L, 2 = e_R, 3 = u_L, 4 = d_L, 5 = u_R,
    /// 6 = d_R; color para los quarks; primera generación; norma de `set_packet_norm`), con el espinor de la helicidad que le
    /// corresponde a su quiralidad en la dirección de k (−1 para L, +1 para R; espín arriba con k = 0).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_sm_packet(&mut self, species: u32, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, colour: u32) {
        if !self.sm.active || ![x, y, z, sigma, kx, ky, kz].iter().all(|v| v.is_finite()) {
            return;
        }
        let sp = (species as usize).min(6);
        let (fi, iso) = SPECIES[sp];
        if !self.sm.quarks && fi >= 2 {
            return;
        }
        let f = FIELDS[fi];
        let col = if f.nc == 3 { (colour as usize).min(2) } else { 0 };
        let k = [kx as f64, ky as f64, kz as f64];
        let spinor = sm_helicity_spinor(k, f.right);
        let nt = self.sm_nt();
        let (amps, sc) = self.sm_gaussian_packet_amps([x as f64, y as f64, z as f64], sigma as f64, k);
        for (i, &amp) in amps.iter().enumerate().take(self.n) {
            if amp.norm_sqr() == 0.0 {
                continue;
            }
            for (sidx, &sp_val) in spinor.iter().enumerate() {
                let kk = i * nt + f.off + sidx * f.ni * f.nc + iso * f.nc + col;
                let v = amp * sp_val * sc;
                self.sm.psi[2 * kk] += v.re;
                self.sm.psi[2 * kk + 1] += v.im;
            }
        }
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Fermiones aleatorios: amplitud gaussiana `amp` en todas las componentes activas (campos fuertes
    /// para las pruebas de Gauss).
    pub fn seed_sm_random(&mut self, amp: f32, seed: u32) {
        if !self.sm.active || !amp.is_finite() {
            return;
        }
        let amp = (amp as f64).clamp(-1e3, 1e3);
        let mut rng = SplitMix64::new(seed as u64 ^ 0x5EED5);
        let nt = self.sm_nt();
        for i in 0..self.n {
            for g in 0..self.sm.ng {
                for (fi, f) in FIELDS.iter().enumerate() {
                    if !self.sm.quarks && fi >= 2 {
                        continue;
                    }
                    for j in 0..2 * f.ni * f.nc {
                        let k = i * nt + g * NGF + f.off + j;
                        self.sm.psi[2 * k] += amp * rng.gauss();
                        self.sm.psi[2 * k + 1] += amp * rng.gauss();
                    }
                }
            }
        }
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Norma de una especie (conversiones ν_L ↔ e_L y e_L ↔ e_R).
    pub fn species_norm(&self, species: u32) -> f64 {
        if !self.sm.active {
            return 0.0;
        }
        (0..self.n).map(|i| self.sm_species_density(i, species as usize)).sum()
    }

    /// Centroide (media circular) de una especie en el eje.
    pub fn species_centroid(&self, species: u32, axis: u32) -> f64 {
        if !self.sm.active {
            return f64::NAN;
        }
        let a = (axis as usize).min(2);
        let l_len = [self.w, self.h, self.d][a];
        if l_len == 0 {
            return f64::NAN;
        }
        let mut marg = vec![0.0f64; l_len];
        for i in 0..self.n {
            let e = self.sm_species_density(i, species as usize);
            if e == 0.0 {
                continue;
            }
            let (x, y, z) = self.coords(i);
            marg[[x, y, z][a]] += e;
        }
        crate::util::circular_mean_marginal(&marg)
    }

    /// Residuos de Gauss [SU(3), SU(2), U(1)_Y] respecto de la referencia guardada.
    pub fn sm_gauss_residuals(&self) -> Vec<f64> {
        if !self.sm.active {
            return vec![0.0; 3];
        }
        if !self.sm.bosons_dynamic {
            // con los bosones fijos (campos externos) no hay ley de Gauss que conservar
            return vec![f64::NAN; 3];
        }
        if !(self.sm.quarks && self.sm.colour_dynamic) || self.sm.g3_ref.len() < 8 * self.n {
            // sin color dinámico, Ẽ₃ no responde a las corrientes: la ley de Gauss de SU(3) no aplica
            let r = self.higgs_gauss_residual_parts();
            return vec![f64::NAN, r[0], r[1]];
        }
        let w = self.higgs_gauss_width();
        let ew_ready = self.higgs_gauss_ready() && self.higgs.g_ref.len() >= w.saturating_mul(self.n);
        let mut worst_ew = [0.0f64; 2];
        let mut g3 = 0.0f64;
        let mut tmp_ew = [0.0f64; 8];
        let mut tmp_c3 = [0.0f64; 8];
        // Pase único por celda: evita invocar `sm_charges_at` dos veces por celda (P2-10).
        for i in 0..self.n {
            let (ry, r2, r3) = self.sm_charges_at_masked(i, true);
            if ew_ready {
                self.higgs_gauss_at_with_sm(i, Some((ry, r2)), &mut tmp_ew);
                for (c, &tc) in tmp_ew.iter().enumerate().take(w) {
                    let d = (tc - self.higgs.g_ref[i * w + c]).abs();
                    let k = if self.higgs.mode == 2 && c == 3 { 1 } else { 0 };
                    worst_ew[k] = crate::util::max_propagating_nan(worst_ew[k], d);
                }
            }
            self.sm_gauss3_at_with_r3(i, &r3, &mut tmp_c3);
            for (c, &tc) in tmp_c3.iter().enumerate() {
                g3 = crate::util::max_propagating_nan(g3, (tc - self.sm.g3_ref[8 * i + c]).abs());
            }
        }
        vec![g3, worst_ew[0], worst_ew[1]]
    }

    /// Guarda la ley de Gauss actual como referencia (tras sembrar el estado).
    pub fn sm_store_gauss_reference(&mut self) {
        if self.sm.active {
            self.sm_store_gauss_ref();
        }
    }

    /// Masas en el vacío (y·v) por sector: [e…, d…, u…], ng valores cada uno, en orden creciente.
    pub fn sm_masses(&self) -> Vec<f64> {
        let v = self.higgs.v;
        self.sm.ys.iter().flat_map(|ys| ys.iter().map(move |y| y * v)).collect()
    }

    /// Bosones dinámicos (por defecto) o fijos (enlaces y Higgs externos).
    pub fn set_sm_bosons_dynamic(&mut self, on: bool) {
        let was = self.sm.bosons_dynamic;
        self.sm.bosons_dynamic = on;
        if self.sm.active && on && !was {
            self.sm_store_gauss_ref();
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// El empuje del Yukawa sobre Π (imprescindible para la ley de Gauss; se puede quitar para
    /// comprobarlo).
    pub fn set_sm_higgs_reaction(&mut self, on: bool) {
        self.sm.reaction = on;
    }
}
