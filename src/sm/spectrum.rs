//! Ley de Gauss del Modelo Estándar, operador en Fourier, matriz CKM y utilidades espectrales.

use super::{svd, FieldDef, FIELDS, NGF, SPECIES};
use crate::linalg::{complete_complex_isometry, eig, m2_apply, orthonormalize_columns, M2};
use crate::rng::SplitMix64;
use crate::spinor::cx;
use crate::sun::C;
use crate::util::min_image;
use crate::QuantumSpacetimeUniverse;

impl QuantumSpacetimeUniverse {
    // ------------------------------------------------------------------ Gauss

    /// Densidades de carga de los fermiones en una celda: `(ρ_Y = Σ q_f·|ψ_f|², ρ₂^c, ρ₃^c)`.
    /// Si `need_su3 == false`, omite los 8 generadores de SU(3) para no desperdiciar ciclos en Gauss EW.
    pub(crate) fn sm_charges_at_masked(&self, i: usize, need_su3: bool) -> (f64, [f64; 3], [f64; 8]) {
        let nt = self.sm_nt();
        let mut ry = 0.0;
        let mut r2 = [0.0f64; 3];
        let mut r3 = [0.0f64; 8];
        let mut t = [0.0f64; 8];
        let z = &self.sm.psi[2 * i * nt..2 * (i + 1) * nt];
        let at = |k: usize| cx(z[2 * k], z[2 * k + 1]);
        for g in 0..self.sm.ng {
            for (fi, f) in FIELDS.iter().enumerate() {
                if !self.sm.quarks && fi >= 2 {
                    continue;
                }
                let blk = f.ni * f.nc;
                for s in 0..2 {
                    let base = g * NGF + f.off + s * blk;
                    let nrm: f64 = (0..blk).map(|j| at(base + j).norm_sqr()).sum();
                    ry += self.sm.gp * f.y * nrm;
                    if f.ni == 2 {
                        for c in 0..f.nc {
                            self.ym.alg.charge(&[at(base + c), at(base + f.nc + c), cx(0.0, 0.0)], &mut t);
                            for (dst, &tv) in r2.iter_mut().zip(&t) {
                                *dst += tv;
                            }
                        }
                    }
                    if need_su3 && f.nc == 3 {
                        for iso in 0..f.ni {
                            self.sm.ym3.alg.charge(&[at(base + iso * 3), at(base + iso * 3 + 1), at(base + iso * 3 + 2)], &mut t);
                            for (dst, &tv) in r3.iter_mut().zip(&t) {
                                *dst += tv;
                            }
                        }
                    }
                }
            }
        }
        (ry, r2, r3)
    }

    /// G de SU(3) en la celda con `r3` ya evaluada: cov-div Ẽ₃ − g_s²·ρ₃.
    pub(super) fn sm_gauss3_at_with_r3(&self, i: usize, r3: &[f64; 8], out: &mut [f64]) {
        self.ym_field_covdiv_at(&self.sm.ym3, i, out);
        let gs2 = self.sm.gs * self.sm.gs;
        for (dst, &rv) in out.iter_mut().take(8).zip(r3) {
            *dst -= gs2 * rv;
        }
    }

    pub(crate) fn sm_store_gauss_ref(&mut self) {
        if !(self.sm.quarks && self.sm.colour_dynamic) {
            // sin color dinámico no hay campo de SU(3) (ni ley de Gauss que guardar)
            self.higgs_store_gauss_ref();
            self.sm.g3_ref = Vec::new();
            return;
        }
        let n = self.n;
        let w = self.higgs_gauss_width();
        let higgs_ok = self.higgs_gauss_ready();
        let Some(need3) = n.checked_mul(8) else {
            return;
        };
        let mut g_ew = std::mem::take(&mut self.higgs.g_ref);
        let mut g3 = std::mem::take(&mut self.sm.g3_ref);
        let ew_ok = higgs_ok && n.checked_mul(w).is_some_and(|need_w| crate::util::try_resize_vec(&mut g_ew, need_w, 0.0f64));
        if ew_ok {
            g_ew.truncate(w * n);
        }
        let c3_ok = crate::util::try_resize_vec(&mut g3, need3, 0.0f64);
        if c3_ok {
            g3.truncate(need3);
        }
        // Pase único por celda: `sm_charges_at_masked(i, true)` evalúa (ρ_Y, ρ₂, ρ₃) una sola vez (P2-10).
        let mut tmp_ew = [0.0f64; 8];
        let mut tmp_c3 = [0.0f64; 8];
        for i in 0..n {
            let (ry, r2, r3) = self.sm_charges_at_masked(i, c3_ok);
            if ew_ok {
                self.higgs_gauss_at_with_sm(i, Some((ry, r2)), &mut tmp_ew);
                g_ew[i * w..(i + 1) * w].copy_from_slice(&tmp_ew[..w]);
            }
            if c3_ok {
                self.sm_gauss3_at_with_r3(i, &r3, &mut tmp_c3);
                g3[8 * i..8 * i + 8].copy_from_slice(&tmp_c3);
            }
        }
        self.higgs.g_ref = g_ew;
        self.sm.g3_ref = g3;
    }

    // ------------------------------------------------------------------ operador en Fourier

    /// Operador de un paso en k (enlaces triviales, Φ uniforme, sin empuje): N × N
    /// con N = 30·ng si `quarks == true`, o N = 6·ng (solo leptones) si `quarks == false`.
    pub(crate) fn sm_step_matrix(&self, parity: usize, k: [f64; 3], phi: [C; 2]) -> Vec<C> {
        let ngf = self.sm_spec_ngf();
        let fields = self.sm_spec_fields();
        let nt = ngf * self.sm.ng;
        let mut m = vec![cx(0.0, 0.0); nt * nt];
        for col in 0..nt {
            let mut z = vec![cx(0.0, 0.0); nt];
            z[col] = cx(1.0, 0.0);
            for (s, &a) in self.sm.seq[parity].iter().enumerate() {
                let mi = self.sm.mat_in[parity][s];
                sm_spin_vec(&mut z, &mi, self.sm.ng, ngf, fields);
                for g in 0..self.sm.ng {
                    for f in fields.iter() {
                        let blk = f.ni * f.nc;
                        for sp in 0..2 {
                            let dir = Self::sm_dir(f, sp);
                            let ph = C::from_polar(1.0, -(dir as f64) * k[a]);
                            for j in 0..blk {
                                z[g * ngf + f.off + sp * blk + j] *= ph;
                            }
                        }
                    }
                }
            }
            let mo = self.sm.mat_out[parity];
            sm_spin_vec(&mut z, &mo, self.sm.ng, ngf, fields);
            let mut dpi = [cx(0.0, 0.0); 2];
            self.sm_yukawa_cell_stride(&mut z, phi, &mut dpi, false, ngf);
            for row in 0..nt {
                m[row * nt + col] = z[row];
            }
        }
        m
    }

    /// Autovalores y autovectores del operador de dos pasos en k (vacío Φ = (0, v)).
    pub(crate) fn sm_two_step_eigen(&self, k: [f64; 3]) -> crate::linalg::Eigen {
        let nt = self.sm_spec_ngf() * self.sm.ng;
        let phi = [cx(0.0, 0.0), cx(self.higgs.v, 0.0)];
        let a = self.sm_step_matrix(0, k, phi);
        let b = self.sm_step_matrix(1, k, phi);
        let mut w = vec![cx(0.0, 0.0); nt * nt];
        for i in 0..nt {
            for j in 0..nt {
                let mut s = cx(0.0, 0.0);
                for l in 0..nt {
                    s += b[i * nt + l] * a[l * nt + j];
                }
                w[i * nt + j] = s;
            }
        }
        eig(w, nt)
    }

    /// |V_CKM| (9) y J de las SVD de Y_u e Y_d: V = W_u†·W_d.
    pub(crate) fn sm_refresh_ckm(&mut self) {
        let ng = self.sm.ng;
        let mut out = vec![0.0f64; 10];
        if ng == 3 {
            let (wu, wd) = (&self.sm.wm[2], &self.sm.wm[1]);
            let mut v = [[cx(0.0, 0.0); 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for g in 0..3 {
                        s += wu[g * 3 + i].conj() * wd[g * 3 + j];
                    }
                    v[i][j] = s;
                    out[3 * i + j] = s.norm();
                }
            }
            out[9] = (v[0][0] * v[1][1] * v[0][1].conj() * v[1][0].conj()).im;
        } else {
            out[0] = 1.0;
        }
        self.sm.ckm = out;
    }

    pub(super) fn sm_set_sector(&mut self, sec: usize, y: Vec<C>) {
        let ng = self.sm.ng;
        let (sv, w, v) = svd(&y, ng);
        self.sm.ys[sec] = sv;
        self.sm.wm[sec] = w;
        self.sm.vm[sec] = v;
        self.sm.ymat[sec] = y;
    }

    /// Densidad de un multiplete en una celda (invariante gauge), sumada sobre generaciones.
    pub(crate) fn sm_field_density(&self, i: usize, fi: usize) -> f64 {
        let f = FIELDS[fi];
        let nt = self.sm_nt();
        let blk = 2 * f.ni * f.nc;
        let mut e = 0.0;
        for g in 0..self.sm.ng {
            let k0 = i * nt + g * NGF + f.off;
            for k in k0..k0 + blk {
                e += self.sm.psi[2 * k].powi(2) + self.sm.psi[2 * k + 1].powi(2);
            }
        }
        e
    }

    /// Densidad de una componente (especie) en una celda, sumada sobre generaciones, espín y color.
    pub(crate) fn sm_species_density(&self, i: usize, sp: usize) -> f64 {
        let (fi, iso) = SPECIES[sp.min(6)];
        let f = FIELDS[fi];
        let nt = self.sm_nt();
        let mut e = 0.0;
        for g in 0..self.sm.ng {
            for s in 0..2 {
                for c in 0..f.nc {
                    let k = i * nt + g * NGF + f.off + s * f.ni * f.nc + iso * f.nc + c;
                    e += self.sm.psi[2 * k].powi(2) + self.sm.psi[2 * k + 1].powi(2);
                }
            }
        }
        e
    }
    /// Extrae de los autoestados del operador de dos pasos en k = 0 una base ortonormal unitaria de
    /// 3 generaciones para `u_L` (`iso = 0`) y `d_L` (`iso = 1`), agrupando subespacios degenerados
    /// mediante ortonormalización DGKS (`linalg::orthonormalize_columns` + `complete_complex_isometry`).
    pub(super) fn sm_walk_left_bases(&self) -> ([[C; 3]; 3], [[C; 3]; 3]) {
        let e = self.sm_two_step_eigen([0.0; 3]);
        let comp = |g: usize, iso: usize, s: usize, c: usize| g * NGF + FIELDS[2].off + s * 6 + iso * 3 + c;
        let extract_basis = |iso: usize, ys: &[f64]| -> [[C; 3]; 3] {
            let targets: [f64; 3] = [ys[0] * self.higgs.v, ys[1] * self.higgs.v, ys[2] * self.higgs.v];
            let mut basis: Vec<Vec<C>> = Vec::with_capacity(3);
            let mut i = 0usize;
            while i < 3 {
                let mut end = i + 1;
                while end < 3 && (targets[end] - targets[i]).abs() <= 1e-5 {
                    end += 1;
                }
                let mult = end - i;
                let tgt = targets[i];
                let tgt_lam = C::from_polar(1.0, -2.0 * tgt);
                let mut cands: Vec<(f64, Vec<C>)> = Vec::new();
                for (k, &lam) in e.values.iter().enumerate() {
                    if (lam - tgt_lam).norm() > 2e-5 {
                        continue;
                    }
                    for s in 0..2 {
                        for c in 0..3 {
                            let v = vec![
                                e.vectors[k][comp(0, iso, s, c)],
                                e.vectors[k][comp(1, iso, s, c)],
                                e.vectors[k][comp(2, iso, s, c)],
                            ];
                            let n2: f64 = v.iter().map(|z| z.norm_sqr()).sum();
                            if n2 > 1e-16 {
                                cands.push((n2, v));
                            }
                        }
                    }
                }
                cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut proj: Vec<Vec<C>> = Vec::with_capacity(cands.len());
                for (_, mut v) in cands {
                    for _ in 0..2 {
                        for prev in &basis {
                            let dot: C = prev.iter().zip(&v).map(|(p, c)| p.conj() * c).sum();
                            for (c, &p) in v.iter_mut().zip(prev) {
                                *c -= dot * p;
                            }
                        }
                    }
                    proj.push(v);
                }
                let ortho = orthonormalize_columns(&proj, 1e-8);
                for v in ortho.into_iter().take(mult) {
                    basis.push(v);
                }
                i = end;
            }
            let rank = basis.len().min(3);
            let mut u = vec![cx(0.0, 0.0); 9];
            for (col, v) in basis.iter().enumerate().take(rank) {
                for (row, &vr) in v.iter().enumerate().take(3) {
                    u[row * 3 + col] = vr;
                }
            }
            if rank < 3 {
                complete_complex_isometry(&mut u, 3, 3, rank);
            }
            let mut out = [[cx(0.0, 0.0); 3]; 3];
            for (col, slot) in out.iter_mut().enumerate() {
                for (row, dst) in slot.iter_mut().enumerate() {
                    *dst = u[row * 3 + col];
                }
            }
            out
        };
        (extract_basis(0, &self.sm.ys[2]), extract_basis(1, &self.sm.ys[1]))
    }
}

/// Aplica una matriz de espín 2×2 a todas las parejas activas de un vector de amplitudes de una celda.
pub(super) fn sm_spin_vec(z: &mut [C], m: &M2, ng: usize, ngf: usize, fields: &[FieldDef]) {
    for g in 0..ng {
        for f in fields.iter() {
            let blk = f.ni * f.nc;
            for j in 0..blk {
                let (p0, p1) = (g * ngf + f.off + j, g * ngf + f.off + blk + j);
                let [na, nb] = m2_apply(m, [z[p0], z[p1]]);
                z[p0] = na;
                z[p1] = nb;
            }
        }
    }
}

/// Matriz unitaria aleatoria (ortonormalización DGKS de columnas gaussianas complejas vía `crate::linalg`).
pub fn random_unitary(n: usize, rng: &mut SplitMix64) -> Vec<C> {
    if n == 0 {
        return Vec::new();
    }
    let cols: Vec<Vec<C>> = (0..n).map(|_| (0..n).map(|_| cx(rng.gauss(), rng.gauss())).collect()).collect();
    let ortho = orthonormalize_columns(&cols, 1e-12);
    let rank = ortho.len().min(n);
    let mut u = vec![cx(0.0, 0.0); n * n];
    for (col, v) in ortho.iter().enumerate().take(rank) {
        for (r, &vr) in v.iter().enumerate() {
            u[r * n + col] = vr;
        }
    }
    if rank < n {
        complete_complex_isometry(&mut u, n, n, rank);
    }
    u
}

/// Autovector de helicidad de `σ · k̂` con autovalor `+1` (quiralidad R) o `−1` (L); espín arriba si `k = 0`.
pub(super) fn sm_helicity_spinor(k: [f64; 3], right: bool) -> [C; 2] {
    let kn = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
    if kn < 1e-12 {
        return [cx(1.0, 0.0), cx(0.0, 0.0)];
    }
    let (th, ph) = ((k[2] / kn).clamp(-1.0, 1.0).acos(), k[1].atan2(k[0]));
    if right {
        [cx((0.5 * th).cos(), 0.0), C::from_polar((0.5 * th).sin(), ph)]
    } else {
        [cx(-(0.5 * th).sin(), 0.0), C::from_polar((0.5 * th).cos(), ph)]
    }
}

impl QuantumSpacetimeUniverse {
    /// Envolvente gaussiana normalizada a `self.packet_norm` centrada en `(x, y, z)` con portadora `k`.
    pub(super) fn sm_gaussian_packet_amps(&self, pos: [f64; 3], sigma: f64, k: [f64; 3]) -> (Vec<C>, f64) {
        let (w, h, d) = (self.w as f64, self.h as f64, self.d as f64);
        let s = sigma.max(0.5);
        let inv_2s2 = 1.0 / (2.0 * s * s);
        let Some(mut amps) = crate::util::try_alloc_vec(self.n, cx(0.0, 0.0)) else {
            return (Vec::new(), 0.0);
        };
        let mut norm = 0.0;
        for (i, amp) in amps.iter_mut().enumerate().take(self.n) {
            let (px, py, pz) = self.coords(i);
            let (dx, dy, dz) = (min_image(px as f64 - pos[0], w), min_image(py as f64 - pos[1], h), min_image(pz as f64 - pos[2], d));
            let arg = (dx * dx + dy * dy + dz * dz) * inv_2s2;
            if arg > 40.0 {
                continue;
            }
            *amp = C::from_polar((-arg).exp(), k[0] * dx + k[1] * dy + k[2] * dz);
            norm += amp.norm_sqr();
        }
        let sc = self.packet_norm.sqrt() / norm.max(1e-300).sqrt();
        (amps, sc)
    }
}
