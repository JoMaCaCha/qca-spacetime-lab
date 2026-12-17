//! Perturbaciones gauge/Higgs del Modelo Estándar, espectro, comprobación GIM y portal Z′.

use super::spectrum::sm_helicity_spinor;
use super::{FIELDS, NGF, SPECIES};
use crate::rng::SplitMix64;
use crate::spinor::cx;
use crate::sun::{Mat, C};
use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Campo externo uniforme en los enlaces de un eje: U₂ = exp(−i·angle·T^gen) y A_Y = ay.
    pub fn set_sm_link_field(&mut self, axis: u32, generator: u32, angle: f32, ay: f32) {
        if !self.sm.active || !(angle.is_finite() && ay.is_finite()) {
            return;
        }
        let a = (axis as usize).min(self.dim - 1);
        let mut th = [0.0f64; 3];
        th[(generator as usize).clamp(1, 3) - 1] = (angle as f64).clamp(-1e6, 1e6);
        let ay = (ay as f64).clamp(-1e6, 1e6);
        let u = self.ym.alg.exp_minus_i(&th);
        for i in 0..self.n {
            self.ym.set_link(a * self.n + i, &u);
            self.em.a[a * self.n + i] = ay;
        }
        self.em.invalidate_phases();
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Añade ruido al Higgs (Φ y Π) para las pruebas de Gauss.
    pub fn perturb_sm_higgs(&mut self, amp: f32, seed: u32) {
        if !self.sm.active || !amp.is_finite() {
            return;
        }
        let amp = (amp as f64).clamp(-1e3, 1e3);
        let mut rng = SplitMix64::new(seed as u64 ^ 0x4846);
        for v in self.higgs.phi.iter_mut() {
            *v += amp * rng.gauss();
        }
        for v in self.higgs.pi.iter_mut() {
            *v += amp * rng.gauss();
        }
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Transformación gauge aleatoria de SU(3)×SU(2)×U(1)_Y (amplitud dada) sobre fermiones, Higgs,
    /// enlaces y campos eléctricos, con las referencias de Gauss. Nada físico debe cambiar.
    pub fn sm_random_gauge(&mut self, amplitude: f32, seed: u32) {
        if !self.sm.active || !amplitude.is_finite() {
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let amp = amplitude as f64;
        // con el color fijo, los enlaces de SU(3) son la identidad y el salto no los lee: no se giran
        let colour = self.sm.quarks && self.sm.colour_dynamic;
        let mat_sz = std::mem::size_of::<Mat>();
        let est_bytes = n.checked_mul(
            mat_sz
                .saturating_mul(if colour { 2 } else { 1 })
                .saturating_add(std::mem::size_of::<f64>()),
        );
        if !self.check_mode_budget(est_bytes, "la transformación gauge del Modelo Estándar") {
            return;
        }
        let Some(mut o2) = crate::util::try_alloc_vec(n, Mat::identity(2)) else {
            self.set_message("Memoria insuficiente para la transformación gauge del Modelo Estándar.");
            return;
        };
        let mut o3 = if colour {
            let Some(v) = crate::util::try_alloc_vec(n, Mat::identity(3)) else {
                self.set_message("Memoria insuficiente para la transformación gauge SU(3) del Modelo Estándar.");
                return;
            };
            v
        } else {
            Vec::new()
        };
        let Some(mut chi) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para las fases U(1) del Modelo Estándar.");
            return;
        };
        let mut rng = SplitMix64::new(seed as u64 ^ 0x6A06E5);
        for slot in &mut o2 {
            *slot = self.ym.alg.exp_minus_i(&[amp * rng.gauss(), amp * rng.gauss(), amp * rng.gauss()]);
        }
        if colour {
            for slot in &mut o3 {
                let mut th = [0.0f64; 8];
                for v in &mut th {
                    *v = amp * rng.gauss();
                }
                *slot = self.sm.ym3.alg.exp_minus_i(&th);
            }
        }
        for slot in &mut chi {
            *slot = amp * rng.gauss();
        }
        let gp = self.sm.gp;
        let nt = self.sm_nt();
        let n_fields = if self.sm.quarks { FIELDS.len() } else { 2 };
        // fermiones (omite sectores de quarks vacíos cuando `quarks == false`)
        for i in 0..n {
            for g in 0..self.sm.ng {
                for f in &FIELDS[..n_fields] {
                    let blk = f.ni * f.nc;
                    let ph = C::from_polar(1.0, gp * f.y * chi[i]);
                    for s in 0..2 {
                        let base = i * nt + g * NGF + f.off + s * blk;
                        let mut v = [cx(0.0, 0.0); 6];
                        for (j, vj) in v.iter_mut().enumerate().take(blk) {
                            *vj = cx(self.sm.psi[2 * (base + j)], self.sm.psi[2 * (base + j) + 1]) * ph;
                        }
                        if f.ni == 2 {
                            for c in 0..f.nc {
                                let r = o2[i].apply(&[v[c], v[f.nc + c], cx(0.0, 0.0)]);
                                v[c] = r[0];
                                v[f.nc + c] = r[1];
                            }
                        }
                        if colour && f.nc == 3 {
                            for iso in 0..f.ni {
                                let r = o3[i].apply(&[v[iso * 3], v[iso * 3 + 1], v[iso * 3 + 2]]);
                                v[iso * 3..iso * 3 + 3].copy_from_slice(&r);
                            }
                        }
                        for (j, &vj) in v.iter().enumerate().take(blk) {
                            self.sm.psi[2 * (base + j)] = vj.re;
                            self.sm.psi[2 * (base + j) + 1] = vj.im;
                        }
                    }
                }
            }
        }
        // Higgs (Y = ½)
        let rot_higgs = |fld: &mut [f64]| {
            for (i, (&om, &ch)) in o2.iter().zip(&chi).enumerate() {
                let ph = C::from_polar(1.0, 0.5 * gp * ch);
                let v = [cx(fld[4 * i], fld[4 * i + 1]) * ph, cx(fld[4 * i + 2], fld[4 * i + 3]) * ph, cx(0.0, 0.0)];
                let r = om.apply(&v);
                fld[4 * i] = r[0].re;
                fld[4 * i + 1] = r[0].im;
                fld[4 * i + 2] = r[1].re;
                fld[4 * i + 3] = r[1].im;
            }
        };
        if self.higgs.phi.len() >= 4 * n && self.higgs.pi.len() >= 4 * n {
            rot_higgs(&mut self.higgs.phi);
            rot_higgs(&mut self.higgs.pi);
            if self.higgs.has_pins && self.higgs.pin_val.len() >= 4 * n {
                rot_higgs(&mut self.higgs.pin_val);
            }
        }
        // enlaces y campos
        let mut tmp = [0.0f64; 8];
        for a in 0..dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                let l = a * n + i;
                let u = o2[ip].mul(&self.ym.link(l)).mul_dag(&o2[i]);
                self.ym.set_link(l, &u);
                let x = self.ym.alg.combine(&self.ym.e[l * 3..l * 3 + 3]);
                let ad = o2[i].mul(&x).mul_dag(&o2[i]);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.e[l * 3..l * 3 + 3].copy_from_slice(&tmp[..3]);
                if colour {
                    let u3 = o3[ip].mul(&self.sm.ym3.link(l)).mul_dag(&o3[i]);
                    self.sm.ym3.set_link(l, &u3);
                    let x3 = self.sm.ym3.alg.combine(&self.sm.ym3.e[l * 8..l * 8 + 8]);
                    let ad3 = o3[i].mul(&x3).mul_dag(&o3[i]);
                    self.sm.ym3.alg.components(&ad3, &mut tmp);
                    self.sm.ym3.e[l * 8..l * 8 + 8].copy_from_slice(&tmp[..8]);
                }
                self.em.a[l] += chi[ip] - chi[i];
            }
        }
        // referencias de Gauss
        let has_gref = self.higgs.g_ref.len() >= 4 * n;
        let has_g3ref = colour && self.sm.g3_ref.len() >= 8 * n;
        for i in 0..n {
            if has_gref {
                let x = self.ym.alg.combine(&self.higgs.g_ref[4 * i..4 * i + 3]);
                let ad = o2[i].mul(&x).mul_dag(&o2[i]);
                self.ym.alg.components(&ad, &mut tmp);
                self.higgs.g_ref[4 * i..4 * i + 3].copy_from_slice(&tmp[..3]);
            }
            if has_g3ref {
                let x3 = self.sm.ym3.alg.combine(&self.sm.g3_ref[8 * i..8 * i + 8]);
                let ad3 = o3[i].mul(&x3).mul_dag(&o3[i]);
                self.sm.ym3.alg.components(&ad3, &mut tmp);
                self.sm.g3_ref[8 * i..8 * i + 8].copy_from_slice(&tmp[..8]);
            }
        }
        self.em.invalidate_phases();
    }

    /// Distancia máxima entre las densidades invariantes gauge (la de cada multiplete: L, e_R, Q_L, u_R
    /// y d_R, sumadas sobre isospín, color y espín) de dos universos. ν_L y e_L por separado no son
    /// invariantes: una transformación de SU(2) los mezcla.
    pub fn sm_density_distance(&self, other: &QuantumSpacetimeUniverse) -> f64 {
        if !self.sm.active || !other.sm.active || other.n != self.n || other.sm.ng != self.sm.ng {
            return f64::NAN;
        }
        let mut d = 0.0f64;
        for i in 0..self.n {
            for fi in 0..5 {
                d = crate::util::max_propagating_nan(d, (self.sm_field_density(i, fi) - other.sm_field_density(i, fi)).abs());
            }
        }
        d
    }

    /// Cuasi-energías por paso del operador de dos pasos en k (vacío Φ = (0, v), enlaces triviales):
    /// −arg(λ)/2 ordenadas.
    pub fn sm_spectrum(&self, kx: f32, ky: f32, kz: f32) -> Vec<f64> {
        if !self.sm.active || !(kx.is_finite() && ky.is_finite() && kz.is_finite()) {
            return Vec::new();
        }
        let e = self.sm_two_step_eigen([kx as f64, ky as f64, kz as f64]);
        let mut v: Vec<f64> = e.values.iter().map(|l| -l.arg() / 2.0).collect();
        v.sort_by(f64::total_cmp);
        v
    }

    /// Matriz |V| de los autovectores del operador de dos pasos en k = 0 (tres generaciones): para
    /// cada estado de masa de tipo u y de tipo d (cuasi-energía positiva), su contenido de generación
    /// en u_L y en d_L; |V|_kl = |a_k†·b_l|, con las masas ordenadas (ortonormalizado en subespacios degenerados).
    pub fn sm_walk_ckm(&self) -> Vec<f64> {
        if !self.sm.active || self.sm.ng != 3 || !self.sm.quarks {
            return Vec::new();
        }
        let (a, b) = self.sm_walk_left_bases();
        let mut out = vec![0.0f64; 9];
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                let ov: C = ai.iter().zip(bj).map(|(x, y)| x.conj() * y).sum();
                out[3 * i + j] = ov.norm();
            }
        }
        out
    }

    /// Fase 14 (LHCb / CMS 2026): comprobación exacta del mecanismo GIM en el modelo estándar de
    /// tres generaciones. Compara la corriente neutra Z⁰ (T³ − sin²θ_W·Q, diagonal en sabor entre
    /// los autoestados de masa de d_L y u_L) frente a la corriente cargada W¹ (mezcla CKM no nula).
    /// Devuelve [max_offdiag_Z_d, max_offdiag_Z_u, max_offdiag_CKM, |V_ts|, |V_cb|, err_unit_CKM, dispersión_gZ_dL].
    pub fn sm_gim_check(&self) -> Vec<f64> {
        if !self.sm.active || self.sm.ng != 3 || !self.sm.quarks {
            return Vec::new();
        }
        let (u_vecs, d_vecs) = self.sm_walk_left_bases();
        let g2_sum = self.sm.g * self.sm.g + self.sm.gp * self.sm.gp;
        let s2w = if g2_sum > 1e-30 { self.sm.gp * self.sm.gp / g2_sum } else { 0.0 };
        let gz_d = -0.5 + (1.0 / 3.0) * s2w;
        let gz_u = 0.5 - (2.0 / 3.0) * s2w;
        // Corriente neutra Z⁰ en la base de sabor: universal g_Z·I₃ → matriz en base de masas
        let mut max_z_d = 0.0f64;
        let mut max_z_u = 0.0f64;
        let mut gz_diag_min = f64::INFINITY;
        let mut gz_diag_max = f64::NEG_INFINITY;
        for i in 0..3 {
            for j in 0..3 {
                let ov_d: C = d_vecs[i].iter().zip(&d_vecs[j]).map(|(x, y)| x.conj() * (gz_d * y)).sum();
                let ov_u: C = u_vecs[i].iter().zip(&u_vecs[j]).map(|(x, y)| x.conj() * (gz_u * y)).sum();
                if i == j {
                    gz_diag_min = crate::util::min_propagating_nan(gz_diag_min, ov_d.re);
                    gz_diag_max = crate::util::max_propagating_nan_ord(gz_diag_max, ov_d.re);
                } else {
                    max_z_d = crate::util::max_propagating_nan(max_z_d, ov_d.norm());
                    max_z_u = crate::util::max_propagating_nan(max_z_u, ov_u.norm());
                }
            }
        }
        // Corriente cargada W¹: V_ij = u_i†·d_j
        let mut vmat = [[cx(0.0, 0.0); 3]; 3];
        let mut max_ckm_off = 0.0f64;
        for (i, ui) in u_vecs.iter().enumerate() {
            for (j, dj) in d_vecs.iter().enumerate() {
                let ov: C = ui.iter().zip(dj).map(|(x, y)| x.conj() * y).sum();
                vmat[i][j] = ov;
                if i != j {
                    max_ckm_off = crate::util::max_propagating_nan(max_ckm_off, ov.norm());
                }
            }
        }
        let mut unit_err = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                let s: C = vmat.iter().map(|row| row[i].conj() * row[j]).sum();
                let tgt = if i == j { cx(1.0, 0.0) } else { cx(0.0, 0.0) };
                unit_err = crate::util::max_propagating_nan(unit_err, (s - tgt).norm());
            }
        }
        vec![max_z_d, max_z_u, max_ckm_off, vmat[2][1].norm(), vmat[1][2].norm(), unit_err, (gz_diag_max - gz_diag_min).abs()]
    }

    /// Fase 14: activa un campo externo BSM de bosón Z' invariante bajo SU(2)_L con cambio de sabor
    /// en el doblete de quarks Q_L (ángulo `theta_bs` en la base de masas de d_L: b_L ↔ s_L y su
    /// compañero de doblete en u_L) y acoplamiento al doblete leptónico L_L (`theta_mu` en la base de
    /// masas de e_L: μ_L y ν_μL) en los enlaces del eje `axis` (solo 3 generaciones).
    /// Con ambos ángulos en 0 se desactiva.
    pub fn set_sm_zprime_field(&mut self, axis: u32, theta_bs: f32, theta_mu: f32) {
        if !self.sm.active || self.sm.ng != 3 || !(theta_bs.is_finite() && theta_mu.is_finite()) {
            self.sm.zp_active = false;
            self.sm.zp_theta_bs = 0.0;
            self.sm.zp_theta_mu = 0.0;
            return;
        }
        let tbs = theta_bs as f64;
        let tmu = theta_mu as f64;
        if tbs == 0.0 && tmu == 0.0 {
            self.sm.zp_active = false;
            self.sm.zp_theta_bs = 0.0;
            self.sm.zp_theta_mu = 0.0;
            return;
        }
        self.sm.zp_axis = (axis as usize).min(self.dim - 1);
        self.sm.zp_theta_bs = tbs;
        self.sm.zp_theta_mu = tmu;
        self.sm.zp_active = true;
        self.sm_refresh_zprime();
    }

    /// Recomputa las matrices `zp_u_d` y `zp_u_l` en la base de sabor actual `W_d`/`W_e` cuando Z' está activo.
    pub(super) fn sm_refresh_zprime(&mut self) {
        if !self.sm.zp_active {
            return;
        }
        if !self.sm.active || self.sm.ng != 3 || self.sm.wm[0].len() < 9 || self.sm.wm[1].len() < 9 {
            self.sm.zp_active = false;
            return;
        }
        let tbs = self.sm.zp_theta_bs;
        let tmu = self.sm.zp_theta_mu;
        // En base de masas de d_L: U_mass = exp(−i θ_bs σ_x^{(1,2)}) mezclando s (1) y b (2)
        let (sn, cs) = tbs.sin_cos();
        let u_mass_d = [
            cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0),
            cx(0.0, 0.0), cx(cs, 0.0), cx(0.0, -sn),
            cx(0.0, 0.0), cx(0.0, -sn), cx(cs, 0.0),
        ];
        // En base de masas de e_L: fase exp(−i θ_mu) sobre μ_L (generación 1)
        let u_mass_l = [
            cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0),
            cx(0.0, 0.0), C::from_polar(1.0, -tmu), cx(0.0, 0.0),
            cx(0.0, 0.0), cx(0.0, 0.0), cx(1.0, 0.0),
        ];
        // Rotamos a la base de sabor: U_flav = W · U_mass · W†
        let rotate_flav = |w: &[C], um: &[C; 9]| -> [C; 9] {
            let mut tmp = [cx(0.0, 0.0); 9];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for k in 0..3 {
                        s += w[i * 3 + k] * um[k * 3 + j];
                    }
                    tmp[i * 3 + j] = s;
                }
            }
            let mut out = [cx(0.0, 0.0); 9];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for k in 0..3 {
                        s += tmp[i * 3 + k] * w[j * 3 + k].conj();
                    }
                    out[i * 3 + j] = s;
                }
            }
            out
        };
        self.sm.zp_u_d = rotate_flav(&self.sm.wm[1], &u_mass_d);
        self.sm.zp_u_l = rotate_flav(&self.sm.wm[0], &u_mass_l);
    }

    /// Inyecta un autoestado de masa (generación `mass_gen` ∈ 0..ng) de un quark o leptón levógiro
    /// (`species`: 1 = e_L, 3 = u_L, 4 = d_L) rotado por W_sec a la base de sabor.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_sm_mass_state(&mut self, species: u32, mass_gen: u32, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, colour: u32) {
        if !self.sm.active || ![x, y, z, sigma, kx, ky, kz].iter().all(|v| v.is_finite()) {
            return;
        }
        let sp = (species as usize).min(6);
        let (fi, iso) = SPECIES[sp];
        if !self.sm.quarks && fi >= 2 {
            return;
        }
        let ng = self.sm.ng;
        let mg = (mass_gen as usize).min(ng - 1);
        let sec = match (fi, iso) {
            (0, _) | (1, _) => 0,
            (2, 1) | (4, _) => 1,
            _ => 2,
        };
        let f = FIELDS[fi];
        let col = if f.nc == 3 { (colour as usize).min(2) } else { 0 };
        let k = [kx as f64, ky as f64, kz as f64];
        let spinor = sm_helicity_spinor(k, f.right);
        let nt = self.sm_nt();
        let (amps, sc) = self.sm_gaussian_packet_amps([x as f64, y as f64, z as f64], sigma as f64, k);
        let blk = f.ni * f.nc;
        let rot = if f.right { &self.sm.vm[sec] } else { &self.sm.wm[sec] };
        for (i, &amp) in amps.iter().enumerate().take(self.n) {
            let a = amp * sc;
            if a.norm_sqr() == 0.0 {
                continue;
            }
            for g in 0..ng {
                let wg = rot[g * ng + mg];
                for (spn, &sp_val) in spinor.iter().enumerate() {
                    let val = a * wg * sp_val;
                    let idx = 2 * (i * nt + g * NGF + f.off + spn * blk + iso * f.nc + col);
                    self.sm.psi[idx] += val.re;
                    self.sm.psi[idx + 1] += val.im;
                }
            }
        }
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Norma proyectada de d_L sobre los tres autoestados de masa [d_L, s_L, b_L] (vía W_d†).
    pub fn sm_down_mass_norms(&self) -> Vec<f64> {
        if !self.sm.active || !self.sm.quarks {
            return Vec::new();
        }
        let ng = self.sm.ng;
        let nt = self.sm_nt();
        let f = FIELDS[2];
        let blk = f.ni * f.nc;
        let wd = &self.sm.wm[1];
        let mut norms = vec![0.0f64; ng];
        for i in 0..self.n {
            for s in 0..2 {
                for c in 0..3 {
                    let mut fg = [cx(0.0, 0.0); 3];
                    for (g, fg_g) in fg.iter_mut().enumerate().take(ng) {
                        let o = 2 * (i * nt + g * NGF + f.off + s * blk + 3 + c);
                        *fg_g = cx(self.sm.psi[o], self.sm.psi[o + 1]);
                    }
                    for (m, norm_m) in norms.iter_mut().enumerate().take(ng) {
                        let mut proj = cx(0.0, 0.0);
                        for (g, &fgg) in fg.iter().enumerate().take(ng) {
                            proj += wd[g * ng + m].conj() * fgg;
                        }
                        *norm_m += proj.norm_sqr();
                    }
                }
            }
        }
        norms
    }
}

impl QuantumSpacetimeUniverse {
    /// Aplica el enlace unitario del Z' BSM sobre d_L (mezcla b_L ↔ s_L) y e_L (fase en μ_L)
    /// justo después del salto a lo largo del eje `zp_axis`.
    pub(super) fn sm_apply_zprime_hop(&self, dst: &mut [f64]) {
        let nt = self.sm_nt();
        let ud = &self.sm.zp_u_d;
        let ul = &self.sm.zp_u_l;
        let apply3 = |u: &[C; 9], dag: bool, v: [C; 3]| -> [C; 3] {
            let mut r = [cx(0.0, 0.0); 3];
            for (i, ri) in r.iter_mut().enumerate() {
                let mut s = cx(0.0, 0.0);
                for (j, &vj) in v.iter().enumerate() {
                    let m = if dag { u[j * 3 + i].conj() } else { u[i * 3 + j] };
                    s += m * vj;
                }
                *ri = s;
            }
            r
        };
        for i in 0..self.n {
            // Doblete completo Q_L = (u_L, d_L): FIELDS[2], iso ∈ {0, 1}, 3 colores.
            // Rotar ambos componentes del doblete con la misma unitaria de sabor preserva
            // exactamente la invariancia gauge SU(2)_L y las leyes de Gauss de SU(3)×SU(2)×U(1)_Y.
            if self.sm.quarks {
                let f = FIELDS[2];
                let blk = f.ni * f.nc;
                for s in 0..2 {
                    let dag = Self::sm_dir(&f, s) < 0;
                    for iso in 0..2 {
                        for c in 0..3 {
                            let lane = iso * 3 + c;
                            let mut v = [cx(0.0, 0.0); 3];
                            for (g, vg) in v.iter_mut().enumerate() {
                                let o = 2 * (i * nt + g * NGF + f.off + s * blk + lane);
                                *vg = cx(dst[o], dst[o + 1]);
                            }
                            let r = apply3(ud, dag, v);
                            for (g, &rg) in r.iter().enumerate() {
                                let o = 2 * (i * nt + g * NGF + f.off + s * blk + lane);
                                dst[o] = rg.re;
                                dst[o + 1] = rg.im;
                            }
                        }
                    }
                }
            }
            // Doblete completo L_L = (ν_L, e_L): FIELDS[0], iso ∈ {0, 1}, 1 color.
            let fl = FIELDS[0];
            let blkl = fl.ni * fl.nc;
            for s in 0..2 {
                let dag = Self::sm_dir(&fl, s) < 0;
                for iso in 0..2 {
                    let mut v = [cx(0.0, 0.0); 3];
                    for (g, vg) in v.iter_mut().enumerate() {
                        let o = 2 * (i * nt + g * NGF + fl.off + s * blkl + iso);
                        *vg = cx(dst[o], dst[o + 1]);
                    }
                    let r = apply3(ul, dag, v);
                    for (g, &rg) in r.iter().enumerate() {
                        let o = 2 * (i * nt + g * NGF + fl.off + s * blkl + iso);
                        dst[o] = rg.re;
                        dst[o + 1] = rg.im;
                    }
                }
            }
        }
    }
}
