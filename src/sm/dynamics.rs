//! Dinámica Yukawa local, saltos quirales acoplados a SU(3)×SU(2)×U(1)_Y y paso del Modelo Estándar.

use super::{
    rot_integrals, yukawa_pair_precomp, FieldDef, HopLink, SmCurrents, SmHopScratch, YukawaRot,
    FIELDS, NGF,
};
use crate::linalg::{m2_apply, M2};
use crate::spinor::cx;
use crate::sun::{quat_apply_dag_doublet, quat_apply_doublet, Mat, C};
use crate::QuantumSpacetimeUniverse;

impl QuantumSpacetimeUniverse {
    #[inline(always)]
    pub(super) fn sm_nt(&self) -> usize {
        NGF * self.sm.ng
    }

    /// Zancada espectral por generación: 30 con quarks, 6 solo leptones (evita modos fantasma).
    #[inline(always)]
    pub(super) fn sm_spec_ngf(&self) -> usize {
        if self.sm.quarks { NGF } else { 6 }
    }

    #[inline(always)]
    pub(super) fn sm_spec_fields(&self) -> &'static [FieldDef] {
        if self.sm.quarks { &FIELDS } else { &FIELDS[..2] }
    }

    /// Paso de Yukawa de una celda (amplitudes `z`, NGF·ng complejos) con Φ fijo; empuja `dpi`.
    pub(crate) fn sm_yukawa_cell(&self, z: &mut [C], phi: [C; 2], dpi: &mut [C; 2], push: bool) {
        self.sm_yukawa_cell_stride(z, phi, dpi, push, NGF);
    }

    /// Paso de Yukawa con zancada por generación `ngf` (`NGF` en malla, `6` en espectro solo leptones).
    /// Precalcula `n = Φ_e / |Φ|` y los ángulos/integrales de rotación una vez por sector y generación,
    /// y especializa `ng == 1` sin copias ni bucles 3×3 de cambio de base.
    pub(super) fn sm_yukawa_cell_stride(&self, z: &mut [C], phi: [C; 2], dpi: &mut [C; 2], push: bool, ngf: usize) {
        let nrm = (phi[0].norm_sqr() + phi[1].norm_sqr()).sqrt();
        if nrm < 1e-300 {
            return;
        }
        let inv_nrm = 1.0 / nrm;
        let n_plain = [phi[0] * inv_nrm, phi[1] * inv_nrm];
        let n_tilde = [phi[1].conj() * inv_nrm, -phi[0].conj() * inv_nrm];
        let ng = self.sm.ng;
        // (sector, campo doblete, campo singlete, tilde)
        let sectors: &[(usize, usize, usize, bool)] = if self.sm.quarks { &[(0, 0, 1, false), (1, 2, 4, false), (2, 2, 3, true)] } else { &[(0, 0, 1, false)] };
        for &(sec, fd, fs, tilde) in sectors {
            let (dd, ss) = (FIELDS[fd], FIELDS[fs]);
            let ncol = dd.nc;
            let (w, v, ys) = (&self.sm.wm[sec], &self.sm.vm[sec], &self.sm.ys[sec]);
            let n_vec = if tilde { n_tilde } else { n_plain };
            let mut rots = [YukawaRot {
                active: false,
                y: 0.0,
                sn: 0.0,
                cs: 1.0,
                f1: 1.0,
                f2: 0.0,
                ic2: 1.0,
                is2: 0.0,
                ics: 0.0,
            }; 3];
            let mut any_active = false;
            for (k, rot) in rots.iter_mut().enumerate().take(ng) {
                let y = ys[k];
                if y != 0.0 {
                    any_active = true;
                    let mu = y * nrm;
                    let (sn, cs) = mu.sin_cos();
                    let (f1, f2, ic2, is2, ics) = if push { rot_integrals(mu) } else { (1.0, 0.0, 1.0, 0.0, 0.0) };
                    *rot = YukawaRot { active: true, y, sn, cs, f1, f2, ic2, is2, ics };
                }
            }
            if !any_active {
                continue;
            }
            if ng == 1 {
                let w0 = w[0];
                let v0 = v[0];
                let trivial_phase = w0 == cx(1.0, 0.0) && v0 == cx(1.0, 0.0);
                let rot0 = &rots[0];
                for s in 0..2 {
                    let d_base = dd.off + s * (2 * ncol);
                    let s_base = ss.off + s * ss.nc;
                    for c in 0..ncol {
                        let i0 = d_base + c;
                        let i1 = d_base + ncol + c;
                        let is = s_base + c;
                        if trivial_phase {
                            let (dn, sn) = yukawa_pair_precomp([z[i0], z[i1]], z[is], n_vec, rot0, tilde, dpi, push);
                            z[i0] = dn[0];
                            z[i1] = dn[1];
                            z[is] = sn;
                        } else {
                            let wc = w0.conj();
                            let vc = v0.conj();
                            let (dn, sn) = yukawa_pair_precomp([wc * z[i0], wc * z[i1]], vc * z[is], n_vec, rot0, tilde, dpi, push);
                            z[i0] = w0 * dn[0];
                            z[i1] = w0 * dn[1];
                            z[is] = v0 * sn;
                        }
                    }
                }
                continue;
            }
            for s in 0..2 {
                for c in 0..ncol {
                    // D_g (2) y S_g por generación, rotados a la base de masas
                    let mut dg = [[cx(0.0, 0.0); 2]; 3];
                    let mut sg = [cx(0.0, 0.0); 3];
                    for g in 0..ng {
                        for iso in 0..2 {
                            dg[g][iso] = z[g * ngf + dd.off + s * (2 * ncol) + iso * ncol + c];
                        }
                        sg[g] = z[g * ngf + ss.off + s * ss.nc + c];
                    }
                    let mut dp = [[cx(0.0, 0.0); 2]; 3];
                    let mut sp = [cx(0.0, 0.0); 3];
                    for k in 0..ng {
                        for g in 0..ng {
                            for iso in 0..2 {
                                dp[k][iso] += w[g * ng + k].conj() * dg[g][iso];
                            }
                            sp[k] += v[g * ng + k].conj() * sg[g];
                        }
                    }
                    for k in 0..ng {
                        let (dn, sn) = yukawa_pair_precomp(dp[k], sp[k], n_vec, &rots[k], tilde, dpi, push);
                        dp[k] = dn;
                        sp[k] = sn;
                    }
                    for g in 0..ng {
                        let mut dsum = [cx(0.0, 0.0); 2];
                        let mut ssum = cx(0.0, 0.0);
                        for k in 0..ng {
                            for iso in 0..2 {
                                dsum[iso] += w[g * ng + k] * dp[k][iso];
                            }
                            ssum += v[g * ng + k] * sp[k];
                        }
                        for iso in 0..2 {
                            z[g * ngf + dd.off + s * (2 * ncol) + iso * ncol + c] = dsum[iso];
                        }
                        z[g * ngf + ss.off + s * ss.nc + c] = ssum;
                    }
                }
            }
        }
    }

    fn sm_apply_spin(&self, psi: &mut [f64], m: &M2) {
        let nt = self.sm_nt();
        let nfields = if self.sm.quarks { 5 } else { 2 };
        for cell in 0..self.n {
            for g in 0..self.sm.ng {
                for f in FIELDS.iter().take(nfields) {
                    let blk = f.ni * f.nc;
                    let base = cell * nt + g * NGF + f.off;
                    for j in 0..blk {
                        let (p0, p1) = (2 * (base + j), 2 * (base + blk + j));
                        let [na, nb] = m2_apply(m, [cx(psi[p0], psi[p0 + 1]), cx(psi[p1], psi[p1 + 1])]);
                        psi[p0] = na.re;
                        psi[p0 + 1] = na.im;
                        psi[p1] = nb.re;
                        psi[p1 + 1] = nb.im;
                    }
                }
            }
        }
    }

    /// Dirección del salto de la componente s′ (base propia de σ_a) de un campo: R, +1 avanza;
    /// L, el salto es exp(+iσ_a·k_a), así que +1 retrocede.
    #[inline(always)]
    pub(super) fn sm_dir(f: &FieldDef, s: usize) -> i32 {
        let base = if s == 0 { 1 } else { -1 };
        if f.right {
            base
        } else {
            -base
        }
    }

    /// Enlace de un salto con sus fases: U₂, U₃ y e^{±iY·θ} de las cinco hipercargas.
    /// Todas las hipercargas son múltiplos enteros de 1/6 (−1/2, −1, +1/6, +2/3, −1/3), por lo que
    /// una sola evaluación trigonométrica `u1 = exp(i·sign·θ/6)` evita 5 llamadas a `sin_cos`.
    #[inline(always)]
    fn sm_hop_link(&self, l: usize, theta: f64, sign: f64, colour: bool) -> HopLink {
        let u1 = C::from_polar(1.0, sign * theta / 6.0); // Y = +1/6
        let u2 = u1 * u1;                                // Y = +1/3
        let u3 = u2 * u1;                                // Y = +1/2
        let u4 = u2 * u2;                                // Y = +2/3
        let u6 = u3 * u3;                                // Y = +1
        // FIELDS order: 0: L (Y=-1/2), 1: e_R (Y=-1), 2: Q_L (Y=+1/6), 3: u_R (Y=+2/3), 4: d_R (Y=-1/3)
        let ph = [u3.conj(), u6.conj(), u1, u4, u2.conj()];
        HopLink { u2: self.ym.link_quat(l), u3: if colour { Some(self.sm.ym3.link(l)) } else { None }, ph }
    }

    /// Salto de un eje con las corrientes, enlace por enlace. Para la celda r: lo que avanza llega de
    /// r − â con U(r − â) y lo que retrocede, de r + â con U(r)†. Las corrientes del enlace (a, r) se
    /// toman antes del salto y se restan directamente sobre `em_e`, `ym_e` y `ym3_e`.
    fn sm_hop_axis(
        &self,
        src: &[f64],
        dst: &mut [f64],
        a: usize,
        mut currents: Option<&mut SmCurrents<'_>>,
        scratch: &mut SmHopScratch,
    ) -> bool {
        let n = self.n;
        let nt = self.sm_nt();
        let colour = self.sm.quarks && self.sm.colour_dynamic;
        let has_cur = currents.is_some();
        let cur3 = has_cur && colour;
        let nfields = if self.sm.quarks { 5 } else { 2 };
        let alg2 = &self.ym.alg;
        let alg3 = &self.sm.ym3.alg;
        let gp = self.sm.gp;
        let g2 = self.sm.g * self.sm.g;
        let gs2 = self.sm.gs * self.sm.gs;
        let mut t = [0.0f64; 8];
        // ρ₃ = Σ ±ψψ† del enlace: J₃^c = Tr(T^c·ρ₃) se proyecta una sola vez por enlace
        let mut rho3 = Mat::zero(3);
        let load = |cell: usize, base: usize, blk: usize| -> [C; 6] {
            let mut v = [cx(0.0, 0.0); 6];
            let o = 2 * (cell * nt + base);
            for (j, vj) in v.iter_mut().enumerate().take(blk) {
                *vj = cx(src[o + 2 * j], src[o + 2 * j + 1]);
            }
            v
        };
        let (w, h, d) = (self.w, self.h, self.d);
        if w == 0 || h == 0 || d == 0 {
            return false;
        }
        let mut hop_cell = |i: usize, im: usize, ip: usize, l: usize, fwd: &HopLink, cur: &HopLink| {
            let bwd = cur.with_conj_ph();
            let mut jy_l = 0.0f64;
            let mut j2_l = [0.0f64; 3];
            if cur3 {
                rho3.a = [cx(0.0, 0.0); 9];
            }
            for g in 0..self.sm.ng {
                for (fi, f) in FIELDS.iter().enumerate().take(nfields) {
                    let blk = f.ni * f.nc;
                    for s in 0..2 {
                        let dir = Self::sm_dir(f, s);
                        let base = g * NGF + f.off + s * blk;
                        let (mut v, k, dag) = if dir > 0 {
                            (load(im, base, blk), fwd, false)
                        } else {
                            (load(ip, base, blk), &bwd, true)
                        };
                        if f.ni == 2 {
                            for c in 0..f.nc {
                                let r = if dag {
                                    quat_apply_dag_doublet(&k.u2, [v[c], v[f.nc + c]])
                                } else {
                                    quat_apply_doublet(&k.u2, [v[c], v[f.nc + c]])
                                };
                                v[c] = r[0];
                                v[f.nc + c] = r[1];
                            }
                        }
                        if let (3, Some(u3)) = (f.nc, &k.u3) {
                            for iso in 0..f.ni {
                                let wv = [v[iso * 3], v[iso * 3 + 1], v[iso * 3 + 2]];
                                let r = if dag { u3.apply_dag(&wv) } else { u3.apply(&wv) };
                                v[iso * 3..iso * 3 + 3].copy_from_slice(&r);
                            }
                        }
                        let ph = k.ph[fi];
                        let o = 2 * (i * nt + base);
                        for (j, &vj) in v.iter().enumerate().take(blk) {
                            let z = vj * ph;
                            dst[o + 2 * j] = z.re;
                            dst[o + 2 * j + 1] = z.im;
                        }
                        if has_cur {
                            // lo que sale de r hacia +a, sin transportar; lo que llega de r + â, ya en el marco de r
                            let (c, sg) = if dir > 0 { (load(i, base, blk), 1.0) } else { (v, -1.0) };
                            let nrm: f64 = c[..blk].iter().map(|z| z.norm_sqr()).sum();
                            jy_l += sg * gp * f.y * nrm;
                            if f.ni == 2 {
                                for cc in 0..f.nc {
                                    alg2.charge(&[c[cc], c[f.nc + cc], cx(0.0, 0.0)], &mut t);
                                    for (j2q, &tq) in j2_l.iter_mut().zip(&t) {
                                        *j2q += sg * tq;
                                    }
                                }
                            }
                            if cur3 && f.nc == 3 {
                                for iso in 0..f.ni {
                                    let wv = &c[iso * 3..iso * 3 + 3];
                                    for (r, &w_r) in wv.iter().enumerate() {
                                        let wr = w_r * sg;
                                        for (dst_r, &wq) in rho3.a[r * 3..r * 3 + 3].iter_mut().zip(wv.iter()) {
                                            *dst_r += wr * wq.conj();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(cur_e) = currents.as_deref_mut() {
                cur_e.em_e[l] -= jy_l;
                for (q, &j2q) in j2_l.iter().enumerate() {
                    cur_e.ym_e[l * 3 + q] -= g2 * j2q;
                }
                if cur3 {
                    for q in 0..8 {
                        cur_e.ym3_e[l * 8 + q] -= gs2 * alg3.tr_t(q, &rho3).re;
                    }
                }
            }
        };
        // Recorrido siempre en orden contiguo (z, y, x) para mantener localidad de caché en `src`/`dst`.
        match a {
            0 => {
                for z in 0..d {
                    for y in 0..h {
                        let row = (z * h + y) * w;
                        let last_l = row + (w - 1);
                        let last_link = self.sm_hop_link(last_l, gp * self.em.a[last_l], 1.0, colour);
                        let mut fwd = last_link;
                        for x in 0..w {
                            let i = row + x;
                            let im = row + if x == 0 { w - 1 } else { x - 1 };
                            let ip = row + if x + 1 == w { 0 } else { x + 1 };
                            let cur = if x + 1 == w {
                                last_link
                            } else {
                                self.sm_hop_link(i, gp * self.em.a[i], 1.0, colour)
                            };
                            hop_cell(i, im, ip, i, &fwd, &cur);
                            fwd = cur;
                        }
                    }
                }
            }
            1 => {
                let prev_row = &mut scratch.row_a;
                let last_row = &mut scratch.row_b;
                prev_row.clear();
                last_row.clear();
                if prev_row.try_reserve(w).is_err() || last_row.try_reserve(w).is_err() {
                    return false;
                }
                for z in 0..d {
                    prev_row.clear();
                    let last_y_row = (z * h + (h - 1)) * w;
                    for x in 0..w {
                        let l = n + last_y_row + x;
                        prev_row.push(self.sm_hop_link(l, gp * self.em.a[l], 1.0, colour));
                    }
                    last_row.clear();
                    last_row.extend_from_slice(prev_row);
                    for y in 0..h {
                        let ym = if y == 0 { h - 1 } else { y - 1 };
                        let yp = if y + 1 == h { 0 } else { y + 1 };
                        let row = (z * h + y) * w;
                        let row_m = (z * h + ym) * w;
                        let row_p = (z * h + yp) * w;
                        for x in 0..w {
                            let i = row + x;
                            let l = n + i;
                            let fwd = prev_row[x];
                            let cur = if y + 1 == h {
                                last_row[x]
                            } else {
                                self.sm_hop_link(l, gp * self.em.a[l], 1.0, colour)
                            };
                            hop_cell(i, row_m + x, row_p + x, l, &fwd, &cur);
                            prev_row[x] = cur;
                        }
                    }
                }
            }
            _ => {
                let wh = w * h;
                let prev_plane = &mut scratch.plane;
                let last_plane = &mut scratch.plane_last;
                prev_plane.clear();
                last_plane.clear();
                if prev_plane.try_reserve(wh).is_err() || (d > 1 && last_plane.try_reserve(wh).is_err()) {
                    return false;
                }
                let last_z_plane = (d - 1) * wh;
                for px in 0..wh {
                    let l = 2 * n + last_z_plane + px;
                    prev_plane.push(self.sm_hop_link(l, gp * self.em.a[l], 1.0, colour));
                }
                if d > 1 {
                    last_plane.extend_from_slice(prev_plane);
                }
                for z in 0..d {
                    let zm = if z == 0 { d - 1 } else { z - 1 };
                    let zp = if z + 1 == d { 0 } else { z + 1 };
                    let plane = z * wh;
                    let plane_m = zm * wh;
                    let plane_p = zp * wh;
                    for (px, prev_slot) in prev_plane.iter_mut().enumerate().take(wh) {
                        let i = plane + px;
                        let l = 2 * n + i;
                        let fwd = *prev_slot;
                        let cur = if d == 1 {
                            fwd
                        } else if z + 1 == d {
                            last_plane[px]
                        } else {
                            self.sm_hop_link(l, gp * self.em.a[l], 1.0, colour)
                        };
                        hop_cell(i, plane_m + px, plane_p + px, l, &fwd, &cur);
                        *prev_slot = cur;
                    }
                }
            }
        }
        true
    }

    /// Un paso del modelo estándar: saltos con corrientes, Yukawa con el empuje sobre Π y, si los
    /// bosones son dinámicos, los subpasos del Higgs con SU(2)×U(1)_Y y los de SU(3).
    pub(crate) fn sm_step(&mut self) {
        let parity = (self.t & 1) as usize;
        let n = self.n;
        let dim = self.dim;
        let mut psi = std::mem::take(&mut self.sm.psi);
        let mut tmp = std::mem::take(&mut self.sm.tmp);
        let mut z = std::mem::take(&mut self.sm.zcell);
        let mut hop_scratch = std::mem::take(&mut self.sm.hop_scratch);
        let nt = self.sm_nt();
        let dynamic = self.sm.bosons_dynamic;
        let colour = self.sm.quarks && self.sm.colour_dynamic;
        let mut em_e = if dynamic { std::mem::take(&mut self.em.e) } else { Vec::new() };
        let mut ym_e = if dynamic { std::mem::take(&mut self.ym.e) } else { Vec::new() };
        let mut ym3_e = if dynamic && colour { std::mem::take(&mut self.sm.ym3.e) } else { Vec::new() };
        if !crate::util::try_resize_vec(&mut z, nt, cx(0.0, 0.0)) {
            self.sm.psi = psi;
            self.sm.tmp = tmp;
            self.sm.zcell = z;
            self.sm.hop_scratch = hop_scratch;
            if dynamic {
                self.em.e = em_e;
                self.ym.e = ym_e;
                if colour {
                    self.sm.ym3.e = ym3_e;
                }
            }
            return;
        }
        z.truncate(nt);
        let mut hop_failed = false;
        for s in 0..self.sm.seq[parity].len() {
            let a = self.sm.seq[parity][s];
            let m = self.sm.mat_in[parity][s];
            self.sm_apply_spin(&mut psi, &m);
            let hop_ok = if dynamic {
                let mut cur = SmCurrents { em_e: &mut em_e, ym_e: &mut ym_e, ym3_e: &mut ym3_e };
                self.sm_hop_axis(&psi, &mut tmp, a, Some(&mut cur), &mut hop_scratch)
            } else {
                self.sm_hop_axis(&psi, &mut tmp, a, None, &mut hop_scratch)
            };
            if !hop_ok {
                // No intercambiar `tmp` sin rellenar sobre `psi` para evitar corrupción silenciosa (P1-6).
                hop_failed = true;
                break;
            }
            if self.sm.zp_active && a == self.sm.zp_axis && self.sm.ng == 3 {
                self.sm_apply_zprime_hop(&mut tmp);
            }
            std::mem::swap(&mut psi, &mut tmp);
        }
        self.sm.hop_scratch = hop_scratch;
        if dynamic {
            self.em.e = em_e;
            self.ym.e = ym_e;
            if colour {
                self.sm.ym3.e = ym3_e;
            }
        }
        if hop_failed {
            self.sm.psi = psi;
            self.sm.tmp = tmp;
            self.sm.zcell = z;
            return;
        }
        let mo = self.sm.mat_out[parity];
        self.sm_apply_spin(&mut psi, &mo);
        // Yukawa con Φ(t) fijo y el empuje exacto sobre Π (omitir integrales de retroacción si los bosones son estáticos)
        let push = self.sm.reaction && dynamic;
        for i in 0..n {
            for (k, zk) in z.iter_mut().enumerate().take(nt) {
                *zk = cx(psi[2 * (i * nt + k)], psi[2 * (i * nt + k) + 1]);
            }
            let phi = [cx(self.higgs.phi[4 * i], self.higgs.phi[4 * i + 1]), cx(self.higgs.phi[4 * i + 2], self.higgs.phi[4 * i + 3])];
            let mut dpi = [cx(0.0, 0.0); 2];
            self.sm_yukawa_cell(&mut z, phi, &mut dpi, push);
            for (k, &zk) in z.iter().enumerate().take(nt) {
                psi[2 * (i * nt + k)] = zk.re;
                psi[2 * (i * nt + k) + 1] = zk.im;
            }
            if push && dynamic {
                for (k, &dk) in dpi.iter().enumerate() {
                    self.higgs.pi[4 * i + 2 * k] += dk.re;
                    self.higgs.pi[4 * i + 2 * k + 1] += dk.im;
                }
            }
        }
        self.sm.psi = psi;
        self.sm.tmp = tmp;
        self.sm.zcell = z;
        if dynamic {
            let s = self.em.substeps.max(1);
            let dt = 1.0 / s as f64;
            for _ in 0..s {
                self.higgs_doublet_substep(dt);
            }
            self.ym.reunitarize_periodic(dim * n);
            if colour {
                std::mem::swap(&mut self.ym, &mut self.sm.ym3);
                self.ym_substeps();
                std::mem::swap(&mut self.ym, &mut self.sm.ym3);
            }
        }
        self.em.invalidate_phases();
        self.t = self.t.wrapping_add(1);
    }
}
