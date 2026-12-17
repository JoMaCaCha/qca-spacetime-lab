//! Dinámica de plaquetas, fuerzas cromomagnéticas y pasos acoplados Grover/Dirac2D SU(N).

use super::cz;
use crate::sun::{
    quat_apply_dag_doublet, quat_apply_doublet, quat_conj, quat_exp_minus_i, quat_load, quat_mul,
    quat_store, su2_charge_doublet, Mat, Quat, C,
};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;

impl QuantumSpacetimeUniverse {
    /// Vector de color del canal k en la celda i.
    #[inline(always)]
    pub(crate) fn colour_vec(&self, i: usize, k: usize) -> [C; 3] {
        if self.sw.active {
            return self.sw_colour_vec(i, k);
        }
        let nco = self.ncol;
        let b = i * 2 * self.nc * nco + 2 * k * nco;
        if b + 2 * nco > self.buffer_read.len() {
            return [cz(); 3];
        }
        let mut v = [cz(); 3];
        for (a, slot) in v.iter_mut().enumerate().take(nco) {
            *slot = Complex::new(self.buffer_read[b + 2 * a] as f64, self.buffer_read[b + 2 * a + 1] as f64);
        }
        v
    }

    /// Componente individual ρ^c(r) = Σ_k ψ_k†·T^c·ψ_k sin computar los otros `ng - 1` generadores (P2-10).
    pub(crate) fn colour_density_component(&self, i: usize, c: usize) -> f64 {
        if self.sw.active && self.sw.distinct && !self.sw.parts.is_empty() {
            let nco = self.ncol;
            let st = 2 * self.sw.ns * nco;
            let mut sum = 0.0;
            for p in &self.sw.parts {
                for k in 0..self.sw.ns {
                    let o = i * st + 2 * k * nco;
                    let mut v = [Complex::new(0.0, 0.0); 3];
                    for a in 0..nco {
                        v[a] = Complex::new(p[o + 2 * a], p[o + 2 * a + 1]);
                    }
                    sum += self.ym.alg.charge_component(&v, c);
                }
            }
            return sum;
        }
        let mut sum = 0.0;
        for k in 0..self.nc {
            let v = self.colour_vec(i, k);
            sum += self.ym.alg.charge_component(&v, c);
        }
        sum
    }

    /// ρ^c(r) = Σ_k ψ_k†·T^c·ψ_k.
    pub(crate) fn colour_density(&self, i: usize, out: &mut [f64]) {
        if self.sw.active && self.sw.distinct && !self.sw.parts.is_empty() {
            self.sw_colour_density_parts(i, out);
            return;
        }
        let ng = self.ym.ng;
        for v in out.iter_mut().take(ng) {
            *v = 0.0;
        }
        let mut tmp = [0.0f64; 8];
        for k in 0..self.nc {
            let v = self.colour_vec(i, k);
            self.ym.alg.charge(&v, &mut tmp);
            for c in 0..ng {
                out[c] += tmp[c];
            }
        }
    }

    /// P_ab(r) = U_b(r)†·U_a(r+b̂)†·U_b(r+â)·U_a(r) en forma de cuaternión compacto de 32 bytes para SU(2) (P2-10).
    #[inline]
    pub(crate) fn ym_plaq_quat(&self, i: usize, a: usize, b: usize) -> Quat {
        let n = self.n;
        let ia = self.nb(i, a, 1);
        let ib = self.nb(i, b, 1);
        let ua = self.ym.link_quat(a * n + i);
        let ub = self.ym.link_quat(b * n + i);
        let ua_b = self.ym.link_quat(a * n + ib);
        let ub_a = self.ym.link_quat(b * n + ia);
        quat_mul(&quat_conj(&ub), &quat_mul(&quat_conj(&ua_b), &quat_mul(&ub_a, &ua)))
    }

    /// P_ab(r) = U_b(r)†·U_a(r+b̂)†·U_b(r+â)·U_a(r) (lazo +a, +b, −a, −b en el marco de r).
    pub(crate) fn ym_plaq_p(&self, i: usize, a: usize, b: usize) -> Mat {
        let n = self.n;
        let ia = self.nb(i, a, 1);
        let ib = self.nb(i, b, 1);
        let ua = self.ym.link(a * n + i);
        let ub = self.ym.link(b * n + i);
        let ua_b = self.ym.link(a * n + ib);
        let ub_a = self.ym.link(b * n + ia);
        ub.dag_mul(&ua_b.dag_mul(&ub_a.mul(&ua)))
    }

    /// Fuerza de Wilson F^c_a(r) = 2κ·Σ_b Im Tr(T^c·[P_ab + Q_ab]) en `force`.
    /// Recorre cada plaqueta única `(a < b)` una sola vez por celda y acumula sus cuatro aportes.
    pub(crate) fn ym_compute_force(&mut self) {
        if self.ym.n == 2 {
            self.ym_compute_force_su2();
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let ng = self.ym.ng;
        let kap2 = 2.0 * self.em.kappa;
        let mut force = std::mem::take(&mut self.ym.force);
        let need_f = dim.saturating_mul(n).saturating_mul(ng);
        if !crate::util::try_resize_vec(&mut force, need_f, 0.0) {
            self.ym.force = force;
            return;
        }
        force.fill(0.0);
        let mut tmp = [0.0f64; 8];
        for a in 0..dim {
            let a_off = a * n;
            for b in (a + 1)..dim {
                let b_off = b * n;
                for i in 0..n {
                    let ia = self.nb(i, a, 1);
                    let ib = self.nb(i, b, 1);
                    let ua = self.ym.link(a_off + i);
                    let ub = self.ym.link(b_off + i);
                    let ua_b = self.ym.link(a_off + ib);
                    let ub_a = self.ym.link(b_off + ia);
                    let a_mat = ub_a.mul(&ua);
                    let b_mat = ua_b.mul(&ub);
                    // P_ab(r) = B†·A; P_ba(r) = P_ab(r)† ⇒ Im Tr(T^c·P_ba) = −Im Tr(T^c·P_ab)
                    let p0 = b_mat.dag_mul(&a_mat);
                    self.ym.alg.im_tr(&p0, &mut tmp);
                    let oa = (a_off + i) * ng;
                    let ob = (b_off + i) * ng;
                    for (c, &tc) in tmp.iter().enumerate().take(ng) {
                        let v = kap2 * tc;
                        force[oa + c] += v;
                        force[ob + c] -= v;
                    }
                    // Q_ba(r+â)·U_b(r+â) = U_a(r)·B†·U_b(r+â)
                    let q_ba = ua.mul_dag(&b_mat).mul(&ub_a);
                    self.ym.alg.im_tr(&q_ba, &mut tmp);
                    let oba = (b_off + ia) * ng;
                    for (c, &tc) in tmp.iter().enumerate().take(ng) {
                        force[oba + c] += kap2 * tc;
                    }
                    // Q_ab(r+b̂)·U_a(r+b̂) = U_b(r)·A†·U_a(r+b̂)
                    let q_ab = ub.mul_dag(&a_mat).mul(&ua_b);
                    self.ym.alg.im_tr(&q_ab, &mut tmp);
                    let oab = (a_off + ib) * ng;
                    for (c, &tc) in tmp.iter().enumerate().take(ng) {
                        force[oab + c] += kap2 * tc;
                    }
                }
            }
        }
        self.ym.force = force;
    }

    /// La misma fuerza en SU(2), con cuaterniones de `crate::sun`, evaluando cada plaqueta `(a < b)` una vez.
    fn ym_compute_force_su2(&mut self) {
        let n = self.n;
        let dim = self.dim;
        let kap2 = 2.0 * self.em.kappa;
        let mut force = std::mem::take(&mut self.ym.force);
        let need_f = dim.saturating_mul(n).saturating_mul(3);
        if !crate::util::try_resize_vec(&mut force, need_f, 0.0) {
            self.ym.force = force;
            return;
        }
        force.fill(0.0);
        let u = &self.ym.u;
        let q = |l: usize| quat_load(&u[8 * l..8 * l + 8]);
        for a in 0..dim {
            let a_off = a * n;
            for b in (a + 1)..dim {
                let b_off = b * n;
                for i in 0..n {
                    let ia = self.nb(i, a, 1);
                    let ib = self.nb(i, b, 1);
                    let ua = q(a_off + i);
                    let ub = q(b_off + i);
                    let ua_b = q(a_off + ib);
                    let ub_a = q(b_off + ia);
                    let a_q = quat_mul(&ub_a, &ua);
                    let b_q = quat_mul(&ua_b, &ub);
                    let b_dag = quat_conj(&b_q);
                    let a_dag = quat_conj(&a_q);
                    let p0 = quat_mul(&b_dag, &a_q);
                    let oa = (a_off + i) * 3;
                    let ob = (b_off + i) * 3;
                    for c in 0..3 {
                        let v = kap2 * p0[c + 1];
                        force[oa + c] += v;
                        force[ob + c] -= v;
                    }
                    let q_ba = quat_mul(&quat_mul(&ua, &b_dag), &ub_a);
                    let oba = (b_off + ia) * 3;
                    for c in 0..3 {
                        force[oba + c] += kap2 * q_ba[c + 1];
                    }
                    let q_ab = quat_mul(&quat_mul(&ub, &a_dag), &ua_b);
                    let oab = (a_off + ib) * 3;
                    for c in 0..3 {
                        force[oab + c] += kap2 * q_ab[c + 1];
                    }
                }
            }
        }
        self.ym.force = force;
    }

    /// Subpasos del campo SU(N) (con el amortiguamiento de `set_relaxation` dentro de cada uno).
    pub(crate) fn ym_substeps(&mut self) {
        let s = self.em.substeps.max(1);
        let inv_s = 1.0 / s as f64;
        let ng = self.ym.ng;
        let links = self.dim * self.n;
        let damp = 1.0 - self.em.eta;
        for _ in 0..s {
            self.ym_compute_force();
            for (ev, &fv) in self.ym.e.iter_mut().zip(&self.ym.force).take(links * ng) {
                *ev = (*ev + inv_s * fv) * damp;
            }
            if self.ym.n == 2 {
                for l in 0..links {
                    let th = [self.ym.e[l * 3] * inv_s, self.ym.e[l * 3 + 1] * inv_s, self.ym.e[l * 3 + 2] * inv_s];
                    let m = &mut self.ym.u[8 * l..8 * l + 8];
                    let un = quat_mul(&quat_load(m), &quat_exp_minus_i(&th));
                    quat_store(&un, m);
                }
            } else {
                let mut th = [0.0f64; 8];
                for l in 0..links {
                    for (c, thc) in th.iter_mut().enumerate().take(ng) {
                        *thc = self.ym.e[l * ng + c] * inv_s;
                    }
                    let ex = self.ym.alg.exp_minus_i(&th[..ng]);
                    let u = self.ym.link(l).mul(&ex);
                    self.ym.set_link(l, &u);
                }
            }
        }
        self.ym.reunitarize_periodic(links);
        self.ym.bump_rev();
    }

    /// Paso del campo tras la materia (modo dinámico): Ẽ −= q²·J y los subpasos.
    pub(crate) fn ym_after_step(&mut self) {
        if self.em.mode != 2 {
            return;
        }
        let q2 = self.em.q * self.em.q;
        for (ev, &jv) in self.ym.e.iter_mut().zip(&self.ym.j) {
            *ev -= q2 * jv;
        }
        self.ym_substeps();
    }

    /// Paso de la caminata de Grover con color (§2.11): moneda por color (o reflexión en muros),
    /// fase con E total, corrientes de color y desplazamiento con los U (o identidad si `em.mode == 0`).
    /// Sin tope.
    pub(crate) fn grover_colour_step<const NC: usize>(&mut self) {
        let nco = self.ncol;
        let namp = NC * nco;
        let stride = 2 * namp;
        let n = self.n;
        // E_eff
        let e_max = self.e_max;
        for (i, dst) in self.e_eff.iter_mut().enumerate().take(n) {
            let b = i * stride;
            let mut e = 0.0f32;
            for &v in &self.buffer_read[b..b + stride] {
                e += v * v;
            }
            *dst = crate::util::e_eff_sat(e, e_max);
        }
        // moneda + fase (o reflexión perfecta en las celdas de muro, idéntica a grover_step)
        let (cm, sm) = (self.cos_m, self.sin_m);
        let f = 2.0 / NC as f32;
        let gamma_phi = self.gravity_phase_active();
        let gam = if gamma_phi { self.grav.gamma_eff() } else { 0.0 };
        let has_walls = self.has_walls;
        let has_pot = self.has_potential;
        for z in 0..self.d {
            for y in 0..self.h {
                for x in 0..self.w {
                    let i = (z * self.h + y) * self.w + x;
                    if has_walls && self.wall[i] != 0 {
                        let p = &mut self.buffer_read[i * stride..(i + 1) * stride];
                        let ch_stride = 2 * nco;
                        for pair in 0..NC / 2 {
                            let o0 = (2 * pair) * ch_stride;
                            let o1 = (2 * pair + 1) * ch_stride;
                            for m in 0..ch_stride {
                                p.swap(o0 + m, o1 + m);
                            }
                        }
                        continue;
                    }
                    let mut wnl = self.omega_nl_at::<NC>(x, y, z);
                    if gamma_phi {
                        wnl += gam * self.phi_total(i);
                    }
                    let theta = if has_pot { self.potential[i] - wnl } else { -wnl };
                    let (ct, st) = crate::util::fast_cos_sin(theta);
                    let p = &mut self.buffer_read[i * stride..(i + 1) * stride];
                    for a in 0..nco {
                        let (mut sr, mut si) = (0.0f32, 0.0f32);
                        for k in 0..NC {
                            sr += p[2 * (k * nco + a)];
                            si += p[2 * (k * nco + a) + 1];
                        }
                        let (fsr, fsi) = (f * sr, f * si);
                        for k in 0..NC {
                            let o = 2 * (k * nco + a);
                            let (re, im) = (p[o], p[o + 1]);
                            let ar = cm * re + sm * (fsi - im);
                            let ai = cm * im - sm * (fsr - re);
                            p[o] = ar * ct + ai * st;
                            p[o + 1] = ai * ct - ar * st;
                        }
                    }
                }
            }
        }
        // Corrientes de color y desplazamiento fusionados en un único pase: en modo dinámico (`em.mode == 2`)
        // evita evaluar `U_a(r)†·ψ_{−a}(r+â)` dos veces, y en SU(2) usa cuaterniones de 32 B en vez de `Mat` 3×3 (P2-10).
        let plus = [3usize, 1, 5];
        let minus = [2usize, 0, 4];
        let ng = self.ym.ng;
        let gauge = self.em.mode != 0;
        let dynamic = self.em.mode == 2;
        {
            let src = std::mem::take(&mut self.buffer_read);
            let mut dst = std::mem::take(&mut self.buffer_write);
            let load = |s: &[f32], i: usize, k: usize| -> [C; 3] {
                let b = i * stride + 2 * k * nco;
                let mut v = [cz(); 3];
                for a in 0..nco {
                    v[a] = Complex::new(s[b + 2 * a] as f64, s[b + 2 * a + 1] as f64);
                }
                v
            };
            let mut ta = [0.0f64; 8];
            let mut tb = [0.0f64; 8];
            for i in 0..n {
                for a in 0..self.dim {
                    let im = self.nb(i, a, -1);
                    let ip = self.nb(i, a, 1);
                    let bp = i * stride + 2 * plus[a] * nco;
                    let bm = i * stride + 2 * minus[a] * nco;
                    if gauge && nco == 2 {
                        let b_im = im * stride + 2 * plus[a] * 2;
                        let b_ip = ip * stride + 2 * minus[a] * 2;
                        let qp = self.ym.link_quat(a * n + im);
                        let vp = quat_apply_doublet(
                            &qp,
                            [
                                Complex::new(src[b_im] as f64, src[b_im + 1] as f64),
                                Complex::new(src[b_im + 2] as f64, src[b_im + 3] as f64),
                            ],
                        );
                        let qc = self.ym.link_quat(a * n + i);
                        let vm = quat_apply_dag_doublet(
                            &qc,
                            [
                                Complex::new(src[b_ip] as f64, src[b_ip + 1] as f64),
                                Complex::new(src[b_ip + 2] as f64, src[b_ip + 3] as f64),
                            ],
                        );
                        if dynamic {
                            let b_i = i * stride + 2 * plus[a] * 2;
                            let v_here = [
                                Complex::new(src[b_i] as f64, src[b_i + 1] as f64),
                                Complex::new(src[b_i + 2] as f64, src[b_i + 3] as f64),
                            ];
                            let qa = su2_charge_doublet(v_here);
                            let qb = su2_charge_doublet(vm);
                            let o = (a * n + i) * 3;
                            self.ym.j[o] = qa[0] - qb[0];
                            self.ym.j[o + 1] = qa[1] - qb[1];
                            self.ym.j[o + 2] = qa[2] - qb[2];
                        }
                        dst[bp] = vp[0].re as f32;
                        dst[bp + 1] = vp[0].im as f32;
                        dst[bp + 2] = vp[1].re as f32;
                        dst[bp + 3] = vp[1].im as f32;
                        dst[bm] = vm[0].re as f32;
                        dst[bm + 1] = vm[0].im as f32;
                        dst[bm + 2] = vm[1].re as f32;
                        dst[bm + 3] = vm[1].im as f32;
                    } else if gauge {
                        let up = self.ym.link(a * n + im);
                        let vp = up.apply(&load(&src, im, plus[a]));
                        let uc = self.ym.link(a * n + i);
                        let vm = uc.apply_dag(&load(&src, ip, minus[a]));
                        if dynamic {
                            let v_here = load(&src, i, plus[a]);
                            self.ym.alg.charge(&v_here, &mut ta);
                            self.ym.alg.charge(&vm, &mut tb);
                            let o = (a * n + i) * ng;
                            for c in 0..ng {
                                self.ym.j[o + c] = ta[c] - tb[c];
                            }
                        }
                        for c in 0..nco {
                            dst[bp + 2 * c] = vp[c].re as f32;
                            dst[bp + 2 * c + 1] = vp[c].im as f32;
                            dst[bm + 2 * c] = vm[c].re as f32;
                            dst[bm + 2 * c + 1] = vm[c].im as f32;
                        }
                    } else {
                        let sp = im * stride + 2 * plus[a] * nco;
                        let sm = ip * stride + 2 * minus[a] * nco;
                        dst[bp..bp + 2 * nco].copy_from_slice(&src[sp..sp + 2 * nco]);
                        dst[bm..bm + 2 * nco].copy_from_slice(&src[sm..sm + 2 * nco]);
                    }
                }
            }
            self.buffer_read = dst;
            self.buffer_write = src;
        }
        self.after_matter_step();
        self.t = self.t.wrapping_add(1);
        self.theta_ref = crate::util::wrap_angle(self.theta_ref + self.mass as f64);
    }

    /// Paso de los quarks de Dirac 2D (§2.14): la caminata de Dirac con enlaces SU(N).
    pub(crate) fn dirac2d_colour_step(&mut self) {
        let (w, h) = (self.w, self.h);
        let n = self.n;
        let nco = self.ncol;
        let stride = 4 * nco;
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let gauge = self.em.mode != 0;
        let dynamic = self.em.mode == 2;
        let ng = self.ym.ng;
        let ld = |b: &[f32], i: usize, comp: usize| -> [C; 3] {
            let o = i * stride + 2 * comp * nco;
            let mut v = [cz(); 3];
            for a in 0..nco {
                v[a] = Complex::new(b[o + 2 * a] as f64, b[o + 2 * a + 1] as f64);
            }
            v
        };
        let st = |b: &mut [f32], i: usize, comp: usize, v: &[C; 3]| {
            let o = i * stride + 2 * comp * nco;
            for a in 0..nco {
                b[o + 2 * a] = v[a].re as f32;
                b[o + 2 * a + 1] = v[a].im as f32;
            }
        };
        let mut ta = [0.0f64; 8];
        let mut tb = [0.0f64; 8];
        // corrientes en x (antes de T_x)
        if dynamic {
            let has_walls = self.has_walls;
            for i in 0..n {
                let ip = self.nb(i, 0, 1);
                if has_walls && (self.wall[i] != 0 || self.wall[ip] != 0) {
                    for c in 0..ng {
                        self.ym.j[i * ng + c] = 0.0;
                    }
                    continue;
                }
                let up = ld(&self.buffer_read, i, 0);
                let w_ = self.ym.link(i).apply_dag(&ld(&self.buffer_read, ip, 1));
                self.ym.alg.charge(&up, &mut ta);
                self.ym.alg.charge(&w_, &mut tb);
                for c in 0..ng {
                    self.ym.j[i * ng + c] = ta[c] - tb[c];
                }
            }
        }
        // T_x y H → buffer_write
        {
            let src = std::mem::take(&mut self.buffer_read);
            let mut dst = std::mem::take(&mut self.buffer_write);
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let im = self.nb(i, 0, -1);
                    let ip = self.nb(i, 0, 1);
                    let mut u = ld(&src, im, 0);
                    let mut d = ld(&src, ip, 1);
                    if gauge {
                        u = self.ym.link(im).apply(&u);
                        d = self.ym.link(i).apply_dag(&d);
                    }
                    let mut a = [cz(); 3];
                    let mut b = [cz(); 3];
                    for c in 0..nco {
                        a[c] = (u[c] + d[c]) * s;
                        b[c] = (u[c] - d[c]) * s;
                    }
                    st(&mut dst, i, 0, &a);
                    st(&mut dst, i, 1, &b);
                }
            }
            if self.has_walls {
                let stride = 2 * self.namp();
                for i in 0..n {
                    if self.wall[i] != 0 {
                        for k in 0..stride {
                            dst[i * stride + k] = 0.0;
                        }
                    }
                }
            }
            self.buffer_read = src;
            self.buffer_write = dst;
        }
        // corrientes en y (antes del salto en y)
        if dynamic {
            let has_walls = self.has_walls;
            for i in 0..n {
                let ip = self.nb(i, 1, 1);
                if has_walls && (self.wall[i] != 0 || self.wall[ip] != 0) {
                    for c in 0..ng {
                        self.ym.j[(n + i) * ng + c] = 0.0;
                    }
                    continue;
                }
                let a = ld(&self.buffer_write, i, 0);
                let w_ = self.ym.link(n + i).apply_dag(&ld(&self.buffer_write, ip, 1));
                self.ym.alg.charge(&a, &mut ta);
                self.ym.alg.charge(&w_, &mut tb);
                for c in 0..ng {
                    self.ym.j[(n + i) * ng + c] = ta[c] - tb[c];
                }
            }
        }
        // salto en y, H, M y e^{−iV} → buffer_read
        let has_v = self.has_potential;
        let mass_field = self.dirac_mass_active();
        {
            let src = std::mem::take(&mut self.buffer_write);
            let mut dst = std::mem::take(&mut self.buffer_read);
            for i in 0..n {
                let im = self.nb(i, 1, -1);
                let ip = self.nb(i, 1, 1);
                let mut a = ld(&src, im, 0);
                let mut b = ld(&src, ip, 1);
                if gauge {
                    a = self.ym.link(n + im).apply(&a);
                    b = self.ym.link(n + i).apply_dag(&b);
                }
                let (cm, sm) = if mass_field { self.dirac_cs(i) } else { (self.cos_m, self.sin_m) };
                let (cm, sm) = (cm as f64, sm as f64);
                let phase = if has_v { C::from_polar(1.0, -(self.potential[i] as f64)) } else { Complex::new(1.0, 0.0) };
                let mut up = [cz(); 3];
                let mut dn = [cz(); 3];
                for c in 0..nco {
                    let u = (a[c] + b[c]) * s;
                    let d = (a[c] - b[c]) * s;
                    up[c] = (u * cm - d * sm) * phase;
                    dn[c] = (u * sm + d * cm) * phase;
                }
                st(&mut dst, i, 0, &up);
                st(&mut dst, i, 1, &dn);
            }
            self.buffer_read = dst;
            self.buffer_write = src;
        }
        if self.has_walls {
            self.absorb_walls();
        }
        self.t = self.t.wrapping_add(1);
    }

    /// En los escenarios de Dirac, los muros absorben: la amplitud que entra se pierde.
    pub(crate) fn absorb_walls(&mut self) {
        let stride = 2 * self.namp();
        for i in 0..self.n {
            if self.wall[i] != 0 {
                for k in 0..stride {
                    self.buffer_read[i * stride + k] = 0.0;
                }
            }
        }
    }
}
