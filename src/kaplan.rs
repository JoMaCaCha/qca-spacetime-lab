//! Fermiones quirales en 3+1D desde una pared en 4+1D (Kaplan, §2.20), a momento físico fijo: para
//! cada k = (k₁, k₂, k₃) el problema es una caminata 1D en la quinta dirección s, con cinco matrices
//! 4×4 que anticonmutan (α_a = τ_x⊗σ_a, α₄ = τ_y⊗1, β = τ_z⊗1). Paso: ψ ← M(m(s))·T₄·T₃·T₂·T₁·ψ, con
//! T_a = exp(−iα_a·k_a) fijas y T₄ el desplazamiento en s en la base propia de α₄. Las paredes en
//! L_s/4 y 3L_s/4 atrapan cada una un Weyl de quiralidad (γ⁵ = τ_x⊗1) opuesta: el doblador que
//! exige Nielsen–Ninomiya está en la otra pared. Es una partícula clásica, no una simulación 4D, y
//! la anomalía (Callan y Harvey) es cuántica.

use crate::linalg::{eig, hermitian_eig, orthonormalize_columns};
use crate::rng::SplitMix64;
use crate::spinor::{cx, dirac_matrix, m4_apply, m4_identity, m4_mul, M4};
use crate::sun::C;
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

pub struct Kaplan {
    pub ls: usize,
    pub m0: f64,
    pub k: [f64; 3],
    pub fixed: bool,
    pub psi: Vec<C>,
    pub tmp: Vec<C>,
    pub t: u32,
    /// T₃·T₂·T₁ (pasos pares) y T₁·T₂·T₃ (impares, orden alternado).
    pub tk: [M4; 2],
    /// Base propia de α₄ (columnas: autovalor +1, +1, −1, −1).
    pub v4: M4,
    /// Adjunta precalculada de `v4` (v4†).
    pub v4_dag: M4,
    /// Fases de masa precalculadas: `(exp(-i·m0), exp(+i·m0))`.
    pub mass_phase: (C, C),
    pub autocorr: Vec<C>,
    pub psi0: Vec<C>,
}

impl Kaplan {
    pub fn new() -> Self {
        let (sm, cm) = 0.3_f64.sin_cos();
        let mut kap = Kaplan {
            ls: 64,
            m0: 0.3,
            k: [0.1, 0.0, 0.0],
            fixed: true,
            psi: Vec::new(),
            tmp: Vec::new(),
            t: 0,
            tk: [m4_identity(), m4_identity()],
            v4: m4_identity(),
            v4_dag: m4_identity(),
            mass_phase: (cx(cm, -sm), cx(cm, sm)),
            autocorr: Vec::new(),
            psi0: Vec::new(),
        };
        kap.rebuild();
        kap
    }

    fn rebuild(&mut self) {
        let t = |a: usize, k: f64| -> M4 {
            let al = dirac_matrix(0, a);
            let (sk, ck) = k.sin_cos();
            let mut m = m4_identity();
            for (mi, ali) in m.iter_mut().zip(al.iter()) {
                for (mij, &alij) in mi.iter_mut().zip(ali.iter()) {
                    *mij = *mij * ck - cx(0.0, sk) * alij;
                }
            }
            m
        };
        let (t1, t2, t3) = (t(0, self.k[0]), t(1, self.k[1]), t(2, self.k[2]));
        self.tk[0] = m4_mul(&t3, &m4_mul(&t2, &t1));
        self.tk[1] = m4_mul(&t1, &m4_mul(&t2, &t3));
        // α₄ = τ_y ⊗ 1: autovectores |τ_y ±⟩ ⊗ |σ⟩
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let ty = [[cx(s, 0.0), cx(s, 0.0)], [cx(0.0, s), cx(0.0, -s)]];
        let mut v = [[cx(0.0, 0.0); 4]; 4];
        for (col, (tsign, sg)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)].into_iter().enumerate() {
            for (tt, ty_row) in ty.iter().enumerate() {
                v[2 * tt + sg][col] = ty_row[tsign];
            }
        }
        self.v4 = v;
        self.v4_dag = Self::dag(&v);
        let (sm, cm) = self.m0.sin_cos();
        self.mass_phase = (cx(cm, -sm), cx(cm, sm));
        let n = 4 * self.ls;
        if self.psi.len() != n {
            self.psi = vec![cx(0.0, 0.0); n];
            self.tmp = vec![cx(0.0, 0.0); n];
        }
    }

    pub fn mass_at(&self, s: usize) -> f64 {
        if s >= self.ls / 4 && s < 3 * self.ls / 4 {
            self.m0
        } else {
            -self.m0
        }
    }

    fn dag(m: &M4) -> M4 {
        let mut r = [[cx(0.0, 0.0); 4]; 4];
        for (i, ri) in r.iter_mut().enumerate() {
            for (j, rij) in ri.iter_mut().enumerate() {
                *rij = m[j][i].conj();
            }
        }
        r
    }

    /// Desplazamiento en s en la base propia de α₄ (las dos componentes +1 avanzan, las −1 retroceden).
    fn shift4(&mut self) {
        let ls = self.ls;
        if ls == 0 || self.psi.len() != 4 * ls || self.tmp.len() != 4 * ls {
            return;
        }
        let vd = self.v4_dag;
        for s in 0..ls {
            let v = [self.psi[4 * s], self.psi[4 * s + 1], self.psi[4 * s + 2], self.psi[4 * s + 3]];
            let r = m4_apply(&vd, &v);
            self.tmp[4 * s..4 * s + 4].copy_from_slice(&r);
        }
        for s in 0..ls {
            let sm = (s + ls - 1) % ls;
            let sp = (s + 1) % ls;
            let v = [self.tmp[4 * sm], self.tmp[4 * sm + 1], self.tmp[4 * sp + 2], self.tmp[4 * sp + 3]];
            let r = m4_apply(&self.v4, &v);
            self.psi[4 * s..4 * s + 4].copy_from_slice(&r);
        }
    }

    fn apply_local(&mut self, m: &M4) {
        if self.ls == 0 || self.psi.len() != 4 * self.ls {
            return;
        }
        for s in 0..self.ls {
            let v = [self.psi[4 * s], self.psi[4 * s + 1], self.psi[4 * s + 2], self.psi[4 * s + 3]];
            let r = m4_apply(m, &v);
            self.psi[4 * s..4 * s + 4].copy_from_slice(&r);
        }
    }

    fn apply_mass(&mut self) {
        if self.ls == 0 || self.psi.len() != 4 * self.ls {
            return;
        }
        let (e_neg, e_pos) = self.mass_phase;
        let (lo, hi) = (self.ls / 4, 3 * self.ls / 4);
        for s in 0..self.ls {
            let (e1, e2) = if s >= lo && s < hi { (e_neg, e_pos) } else { (e_pos, e_neg) };
            self.psi[4 * s] *= e1;
            self.psi[4 * s + 1] *= e1;
            self.psi[4 * s + 2] *= e2;
            self.psi[4 * s + 3] *= e2;
        }
    }

    pub fn step(&mut self) {
        if self.ls == 0 || self.psi.len() != 4 * self.ls || self.tmp.len() != 4 * self.ls {
            return;
        }
        let odd = !self.fixed && (self.t & 1) == 1;
        if odd {
            // M·T₁·T₂·T₃·T₄
            self.shift4();
            let m = self.tk[1];
            self.apply_local(&m);
        } else {
            let m = self.tk[0];
            self.apply_local(&m);
            self.shift4();
        }
        self.apply_mass();
        self.t = self.t.wrapping_add(1);
        if !self.psi0.is_empty() && self.autocorr.len() < crate::spectral::AUTOCORR_MAX {
            let c: C = self.psi0.iter().zip(self.psi.iter()).map(|(a, b)| a.conj() * b).sum();
            self.autocorr.push(c);
        }
    }

    /// Matriz 4L_s × 4L_s del paso (orden fijo) o del operador de dos pasos (alternado).
    pub fn step_matrix(&mut self) -> Vec<C> {
        let n = 4 * self.ls;
        if n == 0 || self.psi.len() != n || self.tmp.len() != n {
            return Vec::new();
        }
        let saved = (self.psi.clone(), self.t, std::mem::take(&mut self.psi0));
        let mut u = vec![cx(0.0, 0.0); n * n];
        let steps = if self.fixed { 1 } else { 2 };
        for col in 0..n {
            for v in self.psi.iter_mut() {
                *v = cx(0.0, 0.0);
            }
            self.psi[col] = cx(1.0, 0.0);
            self.t = 0;
            for _ in 0..steps {
                self.step();
            }
            for row in 0..n {
                u[row * n + col] = self.psi[row];
            }
        }
        self.psi = saved.0;
        self.t = saved.1;
        self.psi0 = saved.2;
        u
    }
}

/// ⟨γ⁵⟩, ⟨Σ·k̂⟩ y la fracción de la norma a menos de 6 celdas de cada pared de un vector de la tira.
fn mode_stats(v: &[C], ls: usize, k: [f64; 3]) -> (f64, f64, f64, f64) {
    let g5 = dirac_matrix(0, 3);
    let kn = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt().max(1e-12);
    let mut hel = [[cx(0.0, 0.0); 4]; 4];
    for (a, &ka) in k.iter().enumerate() {
        let sa = dirac_matrix(3, a);
        for (hi, sai) in hel.iter_mut().zip(sa.iter()) {
            for (hij, &saij) in hi.iter_mut().zip(sai.iter()) {
                *hij += saij * (ka / kn);
            }
        }
    }
    let (mut g, mut h, mut fa, mut fb, mut tot) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (wa, wb) = (ls / 4, 3 * ls / 4);
    let half = wall_half_window(ls);
    for s in 0..ls {
        let x = [v[4 * s], v[4 * s + 1], v[4 * s + 2], v[4 * s + 3]];
        let n: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let gx = m4_apply(&g5, &x);
        let hx = m4_apply(&hel, &x);
        g += (0..4).map(|c| (x[c].conj() * gx[c]).re).sum::<f64>();
        h += (0..4).map(|c| (x[c].conj() * hx[c]).re).sum::<f64>();
        tot += n;
        let da = (s as i64 - wa as i64).abs().min(ls as i64 - (s as i64 - wa as i64).abs());
        let db = (s as i64 - wb as i64).abs().min(ls as i64 - (s as i64 - wb as i64).abs());
        if da <= half {
            fa += n;
        }
        if db <= half {
            fb += n;
        }
    }
    let inv = 1.0 / tot.max(1e-300);
    (g * inv, h * inv, fa * inv, fb * inv)
}

/// Semianchura de ventana por pared acotada a menos de la mitad de la separación `ls / 2`
/// para que las ventanas de las paredes A y B nunca se solapen en tiras cortas (`ls < 26`).
#[inline]
fn wall_half_window(ls: usize) -> i64 {
    6.min(((ls / 4) as i64 - 1).max(0))
}

impl QuantumSpacetimeUniverse {
    /// Autoestados de la tira con |ε| < emax: [ε, pared (0, 1 o −1), ⟨γ⁵⟩, helicidad, fracción en
    /// la pared]. Los estados degenerados de las dos paredes se separan diagonalizando el
    /// proyector de la pared A dentro de cada subespacio degenerado.
    pub(crate) fn kaplan_modes(&mut self, emax: f64) -> Vec<[f64; 5]> {
        let Some(kap) = self.scenario_state.kaplan_mut() else {
            return Vec::new();
        };
        let ls = kap.ls;
        let n = 4 * ls;
        let k = kap.k;
        let per = if kap.fixed { 1.0 } else { 2.0 };
        let mat = kap.step_matrix();
        if n == 0 || mat.len() != n * n {
            return Vec::new();
        }
        let e = eig(mat, n);
        if e.values.len() < n || e.vectors.len() < n {
            return Vec::new();
        }
        let mut idx: Vec<usize> = (0..n).filter(|&i| (-e.values[i].arg() / per).abs() < emax).collect();
        idx.sort_by(|&a, &b| (-e.values[a].arg()).total_cmp(&(-e.values[b].arg())));
        let ang_dist = |a: f64, b: f64| ((a - b + PI).rem_euclid(2.0 * PI) - PI).abs();
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        let mut i = 0usize;
        while i < idx.len() {
            let mut j = i + 1;
            let e0 = -e.values[idx[i]].arg();
            while j < idx.len() && ang_dist(-e.values[idx[j]].arg(), e0) < 1e-7 {
                j += 1;
            }
            clusters.push(idx[i..j].to_vec());
            i = j;
        }
        // Envoltura módulo 2π en el corte ±π: fusionar último y primer clúster si están degenerados mod 2π.
        if clusters.len() >= 2 {
            let e_first = -e.values[clusters[0][0]].arg();
            let e_last = clusters
                .last()
                .and_then(|cl| cl.last())
                .map_or(f64::NAN, |&q| -e.values[q].arg());
            if ang_dist(e_first, e_last) < 1e-7 {
                if let Some(last_cl) = clusters.pop() {
                    clusters[0].extend(last_cl);
                }
            }
        }
        let mut out = Vec::new();
        for cluster in clusters {
            let e0 = -e.values[cluster[0]].arg();
            // subespacio degenerado `cluster`: ortonormaliza con DGKS y diagonaliza P_A
            let raw: Vec<Vec<C>> = cluster.iter().map(|&q| e.vectors[q].clone()).collect();
            let basis = orthonormalize_columns(&raw, 1e-8);
            let d = basis.len();
            if d == 0 {
                continue;
            }
            let mut pa = vec![cx(0.0, 0.0); d * d];
            let wa = ls / 4;
            for a in 0..d {
                for b in 0..d {
                    let mut s = cx(0.0, 0.0);
                    for site in 0..ls {
                        let dd = (site as i64 - wa as i64).abs().min(ls as i64 - (site as i64 - wa as i64).abs());
                        if dd <= ls as i64 / 4 {
                            for c in 0..4 {
                                s += basis[a][4 * site + c].conj() * basis[b][4 * site + c];
                            }
                        }
                    }
                    pa[a * d + b] = s;
                }
            }
            // `pa` es un proyector hermítico `d × d`: `hermitian_eig` devuelve columnas estrictamente ortonormales.
            let (_, sub_vecs) = hermitian_eig(pa, d);
            for col in 0..d {
                let mut v = vec![cx(0.0, 0.0); n];
                for a in 0..d {
                    let va = sub_vecs[a * d + col];
                    for (vv, bb) in v.iter_mut().zip(basis[a].iter()) {
                        *vv += va * bb;
                    }
                }
                let (g, h, fa, fb) = mode_stats(&v, ls, k);
                let wall = if fa > 0.5 { 0.0 } else if fb > 0.5 { 1.0 } else { -1.0 };
                out.push([e0 / per, wall, g, h, fa.max(fb)]);
            }
        }
        out
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.20 (escenario 5): tira de 4+1D a momento físico fijo k, con paredes en L_s/4 y 3L_s/4.
    pub fn set_scenario_kaplan(&mut self, length: u32, m0: f32, k1: f32, k2: f32, k3: f32, fixed_order: bool) {
        if self.scenario != 5 {
            self.set_scenario_core(5, false);
        }
        if self.scenario_state.kaplan_mut().is_none() {
            self.scenario_state = crate::ScenarioState::Kaplan(Box::new(Kaplan::new()));
        }
        let Some(kap) = self.scenario_state.kaplan_mut() else {
            return;
        };
        kap.ls = (length as usize).clamp(16, 256) & !3;
        kap.m0 = crate::util::clamp_finite(m0 as f64, 0.0, 1.5, 0.3);
        kap.k = [
            crate::util::clamp_finite(k1 as f64, -PI, PI, 0.1),
            crate::util::clamp_finite(k2 as f64, -PI, PI, 0.0),
            crate::util::clamp_finite(k3 as f64, -PI, PI, 0.0),
        ];
        kap.fixed = fixed_order;
        kap.psi.clear();
        kap.rebuild();
        kap.t = 0;
        kap.psi0.clear();
        kap.autocorr.clear();
    }

    /// Paquete gaussiano en s sobre la pared 0 (L_s/4) o 1 (3L_s/4), con el espinor de su Weyl de
    /// energía positiva en el continuo: γ⁵ = ∓1 y helicidad ∓1 (levógiro en la pared 0, dextrógiro
    /// en la 1).
    pub fn inject_kaplan_packet(&mut self, wall: u32, sigma: f32) {
        if self.scenario != 5 || !sigma.is_finite() {
            return;
        }
        let Some(kap) = self.scenario_state.kaplan_mut() else {
            return;
        };
        let ls = kap.ls;
        if ls == 0 || kap.psi.len() != 4 * ls {
            return;
        }
        let wall = wall.min(1) as f64;
        let center = if wall == 0.0 { ls / 4 } else { 3 * ls / 4 };
        let sg = crate::util::clamp_finite(sigma as f64, 0.5, (ls as f64) * 4.0, 2.0);
        // el espinor de la pared: autovector de iα₄β (−γ⁵) con el signo de esa pared, proyectado
        // sobre la helicidad positiva o negativa según la quiralidad (Weyl ±σ·k)
        let g5 = dirac_matrix(0, 3);
        let sign = if wall == 0.0 { -1.0 } else { 1.0 };
        let k = kap.k;
        let kn = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt().max(1e-12);
        let mut chi = [cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0)];
        // (1 + sign·γ⁵)/2 y (1 + h·Σ·k̂)/2 con h = sign (energía positiva)
        let mut p = m4_identity();
        for (pi, g5i) in p.iter_mut().zip(g5.iter()) {
            for (pij, &g5ij) in pi.iter_mut().zip(g5i.iter()) {
                *pij = (*pij + g5ij * sign) * 0.5;
            }
        }
        let mut hel = m4_identity();
        for (a, &ka) in k.iter().enumerate() {
            let sa = dirac_matrix(3, a);
            for (hi, sai) in hel.iter_mut().zip(sa.iter()) {
                for (hij, &saij) in hi.iter_mut().zip(sai.iter()) {
                    *hij += saij * (sign * ka / kn);
                }
            }
        }
        for row in &mut hel {
            for cell in row.iter_mut() {
                *cell *= 0.5;
            }
        }
        let pp = m4_mul(&hel, &p);
        for start in [[cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0)], [cx(0.0, 0.0), cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0)], [cx(0.0, 0.0), cx(0.0, 0.0), cx(1.0, 0.0), cx(0.0, 0.0)]] {
            let r = m4_apply(&pp, &start);
            if r.iter().map(|c| c.norm_sqr()).sum::<f64>() > 0.1 {
                chi = r;
                break;
            }
        }
        let nn: f64 = chi.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt().max(1e-300);
        for s in 0..ls {
            let d = crate::util::min_image(s as f64 - center as f64, ls as f64);
            let e = (-d * d / (2.0 * sg * sg)).exp();
            for (c, &chic) in chi.iter().enumerate() {
                kap.psi[4 * s + c] += chic * (e / nn);
            }
        }
        let tot: f64 = kap.psi.iter().map(|c| c.norm_sqr()).sum();
        if tot > 1e-300 {
            let inv = 1.0 / tot.sqrt();
            for v in kap.psi.iter_mut() {
                *v *= inv;
            }
        }
    }

    /// ⟨γ⁵⟩ de la parte de la norma en la ventana disjunta de la pared 0 o 1 (hasta 6 celdas).
    pub fn kaplan_chirality(&self, wall: u32) -> f64 {
        let Some(kap) = self.scenario_state.kaplan() else {
            return 0.0;
        };
        let ls = kap.ls;
        if kap.psi.len() != 4 * ls {
            return 0.0;
        }
        let w0 = if wall == 0 { ls / 4 } else { 3 * ls / 4 };
        let half = wall_half_window(ls);
        let g5 = dirac_matrix(0, 3);
        let (mut g, mut tot) = (0.0, 0.0);
        for s in 0..ls {
            let d = (s as i64 - w0 as i64).abs().min(ls as i64 - (s as i64 - w0 as i64).abs());
            if d > half {
                continue;
            }
            let x = [kap.psi[4 * s], kap.psi[4 * s + 1], kap.psi[4 * s + 2], kap.psi[4 * s + 3]];
            let gx = m4_apply(&g5, &x);
            g += (0..4).map(|c| (x[c].conj() * gx[c]).re).sum::<f64>();
            tot += x.iter().map(|c| c.norm_sqr()).sum::<f64>();
        }
        if tot > 0.0 {
            g / tot
        } else {
            0.0
        }
    }

    /// Autoestados de la tira con |ε| < emax (§3.18): n × 5 valores [ε, pared, ⟨γ⁵⟩, helicidad,
    /// fracción a menos de 6 celdas de su pared].
    pub fn kaplan_spectrum(&mut self, emax: f32) -> Vec<f64> {
        if self.scenario != 5 || !emax.is_finite() || emax <= 0.0 {
            return Vec::new();
        }
        #[cfg(target_arch = "wasm32")]
        if self.scenario_state.kaplan().is_some_and(|k| k.ls > 64) {
            self.set_message("El espectro exacto de Kaplan en navegador admite tiras de hasta Ls = 64 celdas.");
            return Vec::new();
        }
        self.kaplan_modes(emax as f64).into_iter().flatten().collect()
    }

    /// Estado aleatorio en la tira y autocorrelación c(t) = ⟨ψ₀|ψ(t)⟩ en los pasos siguientes.
    pub fn kaplan_start_autocorrelation(&mut self, seed: u32) {
        if self.scenario != 5 {
            return;
        }
        let Some(kap) = self.scenario_state.kaplan_mut() else {
            return;
        };
        if kap.psi.is_empty() {
            return;
        }
        let mut rng = SplitMix64::new(seed as u64 ^ 0x4B41);
        for v in kap.psi.iter_mut() {
            *v = cx(rng.gauss(), rng.gauss());
        }
        let tot: f64 = kap.psi.iter().map(|c| c.norm_sqr()).sum();
        if tot > 1e-300 {
            let inv = 1.0 / tot.sqrt();
            for v in kap.psi.iter_mut() {
                *v *= inv;
            }
        }
        kap.psi0 = kap.psi.clone();
        kap.autocorr.clear();
        kap.autocorr.push(cx(1.0, 0.0));
    }

    /// S(ω) de la autocorrelación de la tira (Hann y relleno ×4): pares [ω, S] con ω ∈ [−π, π).
    pub fn kaplan_autocorrelation_spectrum(&mut self) -> Vec<f32> {
        let Some(kap) = self.scenario_state.kaplan() else {
            return Vec::new();
        };
        let nt = kap.autocorr.len();
        if nt < 4 {
            return Vec::new();
        }
        let l = (4 * nt).next_power_of_two();
        let mut buf = vec![cx(0.0, 0.0); l];
        for (t, dst) in buf.iter_mut().enumerate().take(nt) {
            let wv = 0.5 * (1.0 - (2.0 * PI * t as f64 / (nt - 1) as f64).cos());
            *dst = kap.autocorr[t] * wv;
        }
        let Some(inv) = crate::fftn::try_plan_fft_inverse_f64(l) else {
            return Vec::new();
        };
        let mut scratch = Vec::new();
        if !crate::fftn::fft_1d_with_scratch(&inv, &mut buf, &mut scratch) {
            return Vec::new();
        }
        let mut out = vec![0.0f32; 2 * l];
        for j in 0..l {
            let src = (j + l / 2) % l;
            let mut om = 2.0 * PI * src as f64 / l as f64;
            if om >= PI {
                om -= 2.0 * PI;
            }
            out[2 * j] = om as f32;
            out[2 * j + 1] = buf[src].norm_sqr() as f32;
        }
        out
    }

    /// Fracción de la norma en la ventana disjunta de la pared 0 o 1 (hasta 6 celdas).
    pub fn kaplan_wall_fraction(&self, wall: u32) -> f64 {
        let Some(kap) = self.scenario_state.kaplan() else {
            return 0.0;
        };
        let ls = kap.ls;
        if kap.psi.len() != 4 * ls {
            return 0.0;
        }
        let w0 = if wall == 0 { ls / 4 } else { 3 * ls / 4 };
        let half = wall_half_window(ls);
        let (mut a, mut t) = (0.0, 0.0);
        for s in 0..ls {
            let e: f64 = (0..4).map(|c| kap.psi[4 * s + c].norm_sqr()).sum();
            let d = (s as i64 - w0 as i64).abs().min(ls as i64 - (s as i64 - w0 as i64).abs());
            if d <= half {
                a += e;
            }
            t += e;
        }
        if t > 0.0 {
            a / t
        } else {
            0.0
        }
    }

    pub fn kaplan_length(&self) -> u32 {
        self.scenario_state.kaplan().map_or(0, |k| k.ls as u32)
    }
}

impl QuantumSpacetimeUniverse {
    /// |ψ(s)|² de la tira (L_s valores) para dibujarla.
    pub fn kaplan_density(&self) -> Vec<f64> {
        let Some(kap) = self.scenario_state.kaplan() else {
            return Vec::new();
        };
        (0..kap.ls).map(|s| (0..4).map(|c| kap.psi.get(4 * s + c).map_or(0.0, |v| v.norm_sqr())).sum()).collect()
    }
}
