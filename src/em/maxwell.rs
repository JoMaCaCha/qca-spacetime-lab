//! Dinámica U(1) de Maxwell y fotón oscuro, corrientes de Peierls, Poisson y ley de Gauss.

use crate::fftn::FftN;
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;

impl QuantumSpacetimeUniverse {
    /// Vecino r ± â (usa la tabla precalculada si existe; si no, envuelve directamente en el toro).
    #[inline(always)]
    pub(crate) fn nb(&self, i: usize, axis: usize, dir: i32) -> usize {
        let idx = axis * self.n + i;
        if dir > 0 {
            if let Some(&v) = self.em.nbp.get(idx) {
                return v as usize;
            }
        } else if let Some(&v) = self.em.nbm.get(idx) {
            return v as usize;
        }
        let (x, y, z) = self.coords(i);
        match axis {
            0 => {
                let nx = if dir > 0 {
                    if x + 1 == self.w { 0 } else { x + 1 }
                } else if x == 0 {
                    self.w - 1
                } else {
                    x - 1
                };
                self.idx(nx, y, z)
            }
            1 => {
                let ny = if dir > 0 {
                    if y + 1 == self.h { 0 } else { y + 1 }
                } else if y == 0 {
                    self.h - 1
                } else {
                    y - 1
                };
                self.idx(x, ny, z)
            }
            _ => {
                let nz = if dir > 0 {
                    if z + 1 == self.d { 0 } else { z + 1 }
                } else if z == 0 {
                    self.d - 1
                } else {
                    z - 1
                };
                self.idx(x, y, nz)
            }
        }
    }

    /// Acumula en `force` la fuerza magnética `Σ_b [P_ab(r) − P_ab(r − b̂)]` evaluando cada
    /// plaqueta única `(a < b)` una sola vez por celda y repartiendo sus cuatro aportes.
    pub(crate) fn accumulate_curl_b(&self, field: &[f64], force: &mut [f64], compact: bool, q: f64) {
        let n = self.n;
        let dim = self.dim;
        force[..dim * n].fill(0.0);
        for a in 0..dim {
            let a_off = a * n;
            for b in (a + 1)..dim {
                let b_off = b * n;
                for i in 0..n {
                    let ia = self.nb(i, a, 1);
                    let ib = self.nb(i, b, 1);
                    let bb = field[a_off + i] + field[b_off + ia] - field[a_off + ib] - field[b_off + i];
                    let p = if compact { (q * bb).sin() / q } else { bb };
                    force[a_off + i] += p;
                    force[b_off + ia] += p;
                    force[a_off + ib] -= p;
                    force[b_off + i] -= p;
                }
            }
        }
    }

    /// B_ab(r) de la plaqueta (a, b) con esquina en r para un potencial dado.
    #[inline(always)]
    pub(crate) fn plaquette_b_from(&self, field: &[f64], i: usize, a: usize, b: usize) -> f64 {
        let n = self.n;
        let ia = self.nb(i, a, 1);
        let ib = self.nb(i, b, 1);
        field[a * n + i] + field[b * n + ia] - field[a * n + ib] - field[b * n + i]
    }

    /// B_ab(r) de la plaqueta (a, b) con esquina en r.
    #[inline(always)]
    pub(crate) fn plaquette_b(&self, i: usize, a: usize, b: usize) -> f64 {
        if self.em.a.len() < self.dim * self.n {
            return 0.0;
        }
        self.plaquette_b_from(&self.em.a, i, a, b)
    }

    pub(crate) fn em_refresh_phases(&mut self) {
        if !self.ensure_em_static_buffers() {
            return;
        }
        let q = self.em.q;
        let links = self.dim * self.n;
        for l in 0..links {
            let (sn, cs) = (q * self.em.a[l]).sin_cos();
            self.em.ph[2 * l] = cs as f32;
            self.em.ph[2 * l + 1] = sn as f32;
        }
        self.em.ph_valid = true;
    }

    /// Corrientes de la materia (Grover) tras la moneda y antes del desplazamiento:
    /// J_a(r) = |ψ_{+a}(r)|² − |ψ_{−a}(r + â)|².
    fn grover_currents<const NC: usize>(&mut self) {
        let stride = 2 * NC;
        let n = self.n;
        // canales que avanzan en +a y en −a: x: E(3)/W(2); y: S(1)/N(0); z: B(5)/F(4)
        let plus = [3usize, 1, 5];
        let minus = [2usize, 0, 4];
        for a in 0..self.dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                let bp = i * stride + 2 * plus[a];
                let bm = ip * stride + 2 * minus[a];
                let p = &self.buffer_read;
                let jp = (p[bp] as f64).powi(2) + (p[bp + 1] as f64).powi(2);
                let jm = (p[bm] as f64).powi(2) + (p[bm + 1] as f64).powi(2);
                self.em.j[a * n + i] = jp - jm;
            }
        }
    }

    /// Desplazamiento *gather* con las fases de Peierls: lo que avanza en el sentido del enlace
    /// toma e^{+iqA}, lo que va en contra, e^{−iqA}.
    pub(crate) fn shift_pass_u1<const NC: usize>(&mut self) {
        let stride = 2 * NC;
        let (w, h, d) = (self.w, self.h, self.d);
        let n = self.n;
        let cap = self.e_cap;
        self.cap_stack.clear();
        let ph = std::mem::take(&mut self.em.ph);
        {
            let src = &self.buffer_read;
            let dst = &mut self.buffer_write;
            let mul = |dst: &mut [f32], o: usize, s: &[f32], so: usize, c: f32, sn: f32| {
                let (re, im) = (s[so], s[so + 1]);
                dst[o] = re * c - im * sn;
                dst[o + 1] = re * sn + im * c;
            };
            let cap_hi = cap * (1.0 + crate::walk::CAP_TOLERANCE);
            let check_cap = cap > 0.0 && cap_hi.is_finite() && self.cap_flag.len() >= n;
            let has_walls = self.has_walls && self.wall.len() >= n;
            for z in 0..d {
                let zm = if z == 0 { d - 1 } else { z - 1 };
                let zp = if z + 1 == d { 0 } else { z + 1 };
                let z_base = z * h;
                let zm_base = zm * h;
                let zp_base = zp * h;
                for y in 0..h {
                    let ym = if y == 0 { h - 1 } else { y - 1 };
                    let yp = if y + 1 == h { 0 } else { y + 1 };
                    let row = (z_base + y) * w;
                    let row_yp = (z_base + yp) * w;
                    let row_ym = (z_base + ym) * w;
                    let row_zp = (zp_base + y) * w;
                    let row_zm = (zm_base + y) * w;
                    let mut step_cell = |x: usize, xm: usize, xp: usize| {
                        let i = row + x;
                        let b = i * stride;
                        // N(0) ← (x, y+1) con e^{−iqA_y(r)}
                        let ly = n + i;
                        mul(dst, b, src, (row_yp + x) * stride, ph[2 * ly], -ph[2 * ly + 1]);
                        // S(1) ← (x, y−1) con e^{+iqA_y(x, y−1)}
                        let i_ym = row_ym + x;
                        let l_ym = n + i_ym;
                        mul(dst, b + 2, src, i_ym * stride + 2, ph[2 * l_ym], ph[2 * l_ym + 1]);
                        // W(2) ← (x+1, y) con e^{−iqA_x(r)}
                        mul(dst, b + 4, src, (row + xp) * stride + 4, ph[2 * i], -ph[2 * i + 1]);
                        // E(3) ← (x−1, y) con e^{+iqA_x(x−1, y)}
                        let i_xm = row + xm;
                        mul(dst, b + 6, src, i_xm * stride + 6, ph[2 * i_xm], ph[2 * i_xm + 1]);
                        if NC == 6 {
                            let lz = 2 * n + i;
                            mul(dst, b + 8, src, (row_zp + x) * stride + 8, ph[2 * lz], -ph[2 * lz + 1]);
                            let i_zm = row_zm + x;
                            let l_zm = 2 * n + i_zm;
                            mul(dst, b + 10, src, i_zm * stride + 10, ph[2 * l_zm], ph[2 * l_zm + 1]);
                        }
                        if check_cap && !(has_walls && self.wall[i] != 0) {
                            let e = crate::walk::pair_sum_sq::<NC>(&dst[b..b + stride]);
                            if e > cap_hi && self.cap_stack.try_reserve(1).is_ok() {
                                self.cap_stack.push_back(i as u32);
                                self.cap_flag[i] = 1;
                            }
                        }
                    };
                    if w == 1 {
                        step_cell(0, 0, 0);
                    } else {
                        step_cell(0, w - 1, 1);
                        for x in 1..(w - 1) {
                            step_cell(x, x - 1, x + 1);
                        }
                        step_cell(w - 1, w - 2, 0);
                    }
                }
            }
        }
        self.em.ph = ph;
        std::mem::swap(&mut self.buffer_read, &mut self.buffer_write);
    }

    /// Paso de la materia de Grover con U(1): corrientes, desplazamiento con fases.
    pub(crate) fn grover_u1_step<const NC: usize>(&mut self) {
        if !self.ensure_em_buffers() {
            return;
        }
        if self.em.mode == 2 {
            self.grover_currents::<NC>();
        }
        if !self.em.ph_valid {
            self.em_refresh_phases();
        }
        if self.em.ph.len() < 2 * self.dim * self.n {
            return;
        }
        self.shift_pass_u1::<NC>();
    }

    /// Dinámica del campo tras el paso de la materia (y, con U(1) estático, el E uniforme externo).
    pub(crate) fn em_after_step(&mut self) {
        if self.em.mode == 0 {
            return;
        }
        if !self.ensure_em_buffers() {
            return;
        }
        let n = self.n;
        let dim = self.dim;
        match self.em.mode {
            1 => {
                let ue = self.em.uniform_e;
                if ue.iter().any(|v| *v != 0.0) {
                    for (a, &ue_a) in ue.iter().enumerate().take(dim) {
                        if ue_a != 0.0 {
                            for v in self.em.a[a * n..(a + 1) * n].iter_mut() {
                                *v -= ue_a;
                            }
                        }
                    }
                    self.em.invalidate_phases();
                }
            }
            2 => {
                let q = self.em.q;
                let links = dim * n;
                for (ev, &jv) in self.em.e.iter_mut().zip(&self.em.j).take(links) {
                    *ev -= q * jv;
                }
                if self.em.has_j_ext {
                    let f = if self.em.j_ext_omega != 0.0 { (self.em.j_ext_omega * self.t as f64).sin() } else { 1.0 };
                    let f = if self.em.j_ext_ramp > 0 { f * (self.t as f64 / self.em.j_ext_ramp as f64).min(1.0) } else { f };
                    for (ev, &jv) in self.em.e.iter_mut().zip(&self.em.j_ext).take(links) {
                        *ev -= f * jv;
                    }
                }
                self.maxwell_substeps();
                self.em.invalidate_phases();
            }
            _ => {}
        }
    }

    /// s subpasos de Maxwell (rotacional, A ← A − E/s), con el amortiguamiento dentro de cada uno.
    /// Si el fotón oscuro U(1)_D está activo (Fase 14), evoluciona el hamiltoniano exacto acoplado
    /// con mezcla cinética ε y masa m_A', conservando exactamente la ley de Gauss visible.
    pub(crate) fn maxwell_substeps(&mut self) {
        if !self.ensure_em_full_buffers() {
            return;
        }
        if self.em.dp_active {
            self.maxwell_dark_photon_substeps();
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        let s = self.em.substeps.max(1);
        let ks = self.em.kappa / s as f64;
        let inv_s = 1.0 / s as f64;
        let compact = self.em.compact && self.em.q.abs() >= 1e-15;
        let q = self.em.q;
        let mut force = std::mem::take(&mut self.em.j); // la corriente ya se usó: búfer de trabajo
        force.resize(links, 0.0);
        let damp = if self.em.damp_outside { 1.0 } else { 1.0 - self.em.eta };
        for _ in 0..s {
            self.accumulate_curl_b(&self.em.a, &mut force, compact, q);
            for (ev, &fv) in self.em.e.iter_mut().zip(&force).take(links) {
                *ev = (*ev + ks * fv) * damp;
            }
            if self.em.has_absorb {
                for a in 0..dim {
                    for i in 0..n {
                        let f = 1.0 - self.em.absorb[i] as f64;
                        self.em.e[a * n + i] *= f;
                        self.em.a[a * n + i] *= f;
                    }
                }
            }
            for (av, &ev) in self.em.a.iter_mut().zip(&self.em.e).take(links) {
                *av -= ev * inv_s;
            }
        }
        if self.em.damp_outside && self.em.eta > 0.0 {
            let f = 1.0 - self.em.eta;
            for ev in self.em.e.iter_mut().take(links) {
                *ev *= f;
            }
        }
        force.fill(0.0);
        self.em.j = force;
    }

    /// Garantiza estabilidad CFL del leapfrog acoplado del fotón oscuro:
    /// `dt_sub² · (4·dim·κ + m_A'² / (1 − ε²)) ≤ 3.2 < 4.0`.
    /// Primero sube `substeps` hasta 4 si es necesario y, si aún excede el límite, acota `dp_mass`.
    pub(super) fn enforce_dark_photon_cfl(&mut self) {
        if !self.em.dp_active {
            return;
        }
        const CFL_LIMIT: f64 = 3.2;
        self.em.dp_eps = crate::util::clamp_finite(self.em.dp_eps, -0.99, 0.99, 0.0);
        self.em.dp_mass = if self.em.dp_mass.is_finite() { self.em.dp_mass.max(0.0) } else { 0.0 };
        let one_minus_e2 = (1.0 - self.em.dp_eps * self.em.dp_eps).max(1e-6);
        let w2_em = 4.0 * self.dim as f64 * self.em.kappa;
        let w2_m = self.em.dp_mass * self.em.dp_mass / one_minus_e2;
        let w2 = w2_em + w2_m;
        let s0 = self.em.substeps.max(1);
        if w2 > CFL_LIMIT * (s0 as f64) * (s0 as f64) {
            let s_req = if w2.is_finite() {
                (w2 / CFL_LIMIT).sqrt().ceil().clamp(1.0, 4.0) as u32
            } else {
                4
            };
            // Nunca reducir `self.em.substeps` por debajo de `s0` (protege límites CFL más estrictos).
            self.em.substeps = s0.max(s_req);
        }
        let sf = self.em.substeps.max(1) as f64;
        let budget = (CFL_LIMIT * sf * sf - w2_em).max(0.0);
        let max_mass = (budget * one_minus_e2).sqrt();
        if !self.em.dp_mass.is_finite() || self.em.dp_mass > max_mass {
            self.em.dp_mass = max_mass;
        }
    }

    /// Subpasos de Maxwell acoplados a un fotón oscuro U(1)_D con mezcla cinética ε y masa m_A':
    /// H = (E² + E_D² − 2ε·E·E_D)/(2(1−ε²)) + (κ/2)(B² + B_D² + 2ε·B·B_D) + (m_A'²/2)·A_D².
    /// La divergencia del rotacional es idénticamente nula, por lo que div E = q·ρ + ρ_ext sigue exacta.
    fn maxwell_dark_photon_substeps(&mut self) {
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        let eps = self.em.dp_eps.clamp(-0.99, 0.99);
        let inv = 1.0 / (1.0 - eps * eps);
        let m2 = self.em.dp_mass * self.em.dp_mass;
        let w2 = 4.0 * dim as f64 * self.em.kappa + m2 * inv;
        let s_cfl = if w2.is_finite() && w2 > 0.0 {
            ((w2 / 3.2).sqrt().ceil() as u32).clamp(1, 64)
        } else {
            1
        };
        let s = self.em.substeps.max(s_cfl);
        let dt = 1.0 / s as f64;
        let ks = self.em.kappa * dt;
        let q = self.em.q;
        let compact = self.em.compact && q.abs() >= 1e-15;
        let mut force_v = std::mem::take(&mut self.em.j);
        let mut force_d = std::mem::take(&mut self.em.dp_force);
        force_v.resize(links, 0.0);
        force_d.resize(links, 0.0);
        let damp = if self.em.damp_outside { 1.0 } else { 1.0 - self.em.eta };
        for _ in 0..s {
            force_v[..links].fill(0.0);
            force_d[..links].fill(0.0);
            for a in 0..dim {
                let a_off = a * n;
                for b in (a + 1)..dim {
                    let b_off = b * n;
                    for i in 0..n {
                        let ia = self.nb(i, a, 1);
                        let ib = self.nb(i, b, 1);
                        let bv = self.em.a[a_off + i] + self.em.a[b_off + ia] - self.em.a[a_off + ib] - self.em.a[b_off + i];
                        let bd = self.em.dp_a[a_off + i] + self.em.dp_a[b_off + ia] - self.em.dp_a[a_off + ib] - self.em.dp_a[b_off + i];
                        // Acción visible compacta (1 - cos(q B_v))/q² cuando `compact` está activo + mezcla lineal ε B_v B_D
                        let pv = if compact { (q * bv).sin() / q } else { bv };
                        let fv_p = pv + eps * bd;
                        let fd_p = bd + eps * bv;
                        force_v[a_off + i] += fv_p;
                        force_v[b_off + ia] += fv_p;
                        force_v[a_off + ib] -= fv_p;
                        force_v[b_off + i] -= fv_p;
                        force_d[a_off + i] += fd_p;
                        force_d[b_off + ia] += fd_p;
                        force_d[a_off + ib] -= fd_p;
                        force_d[b_off + i] -= fd_p;
                    }
                }
            }
            for l in 0..links {
                self.em.e[l] = (self.em.e[l] + ks * force_v[l]) * damp;
                self.em.dp_e[l] = (self.em.dp_e[l] + ks * force_d[l] + dt * m2 * self.em.dp_a[l]) * damp;
            }
            if self.em.has_absorb {
                for a in 0..dim {
                    for i in 0..n {
                        let f = 1.0 - self.em.absorb[i] as f64;
                        let l = a * n + i;
                        self.em.e[l] *= f;
                        self.em.a[l] *= f;
                        self.em.dp_e[l] *= f;
                        self.em.dp_a[l] *= f;
                    }
                }
            }
            for l in 0..links {
                let ev = self.em.e[l];
                let ed = self.em.dp_e[l];
                self.em.a[l] -= dt * inv * (ev - eps * ed);
                self.em.dp_a[l] -= dt * inv * (ed - eps * ev);
            }
        }
        if self.em.damp_outside && self.em.eta > 0.0 {
            let f = 1.0 - self.em.eta;
            for l in 0..links {
                self.em.e[l] *= f;
                self.em.dp_e[l] *= f;
            }
        }
        force_v.fill(0.0);
        self.em.j = force_v;
        self.em.dp_force = force_d;
    }

    /// Anota un reparto del tope como corriente en el enlace por el que pasa (§2.5).
    pub(crate) fn em_book(&mut self, from: usize, to: usize, axis: usize, dir: i32, amount: f64) {
        if !self.ensure_em_full_buffers() {
            return;
        }
        let n = self.n;
        let q = self.em.q;
        if dir > 0 {
            // de r a r + â: corriente +amount en el enlace r → r + â
            self.em.e[axis * n + from] -= q * amount;
        } else {
            // de r a r − â: corriente −amount en el enlace (r − â) → r
            self.em.e[axis * n + to] += q * amount;
        }
    }

    /// Resuelve in-place −∇²_red φ = Re(buf) − ⟨Re(buf)⟩ en el toro (salida en `buf[i].re`).
    pub(crate) fn poisson_solve_torus_inplace(&self, buf: &mut [Complex<f64>], fft: &mut FftN) {
        let n = self.n;
        if n == 0 || buf.len() < n {
            return;
        }
        let mean = buf[..n].iter().map(|z| z.re).sum::<f64>() / n as f64;
        for bi in &mut buf[..n] {
            *bi = Complex::new(bi.re - mean, 0.0);
        }
        fft.forward(&mut buf[..n]);
        for (i, bi) in buf.iter_mut().enumerate().take(n) {
            let (x, y, z) = self.coords(i);
            let mut lam = 2.0 * (1.0 - (2.0 * PI * x as f64 / self.w as f64).cos())
                + 2.0 * (1.0 - (2.0 * PI * y as f64 / self.h as f64).cos());
            if self.dim == 3 {
                lam += 2.0 * (1.0 - (2.0 * PI * z as f64 / self.d as f64).cos());
            }
            *bi = if lam > 1e-12 { *bi / lam } else { Complex::new(0.0, 0.0) };
        }
        fft.inverse(&mut buf[..n]);
    }

    /// Resuelve −∇²_red φ = src (media nula) y suma −∇φ a E (diferencias hacia delante en los enlaces).
    pub(crate) fn em_add_gradient_field(&mut self, src: &[f64]) {
        if !self.ensure_em_full_buffers() {
            return;
        }
        let n = self.n;
        let Some(mut fft) = self.take_fft() else {
            return;
        };
        if self.em.cbuf.len() != n {
            let Some(v) = crate::util::try_alloc_vec(n, Complex::new(0.0, 0.0)) else {
                self.fft = Some(fft);
                self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
                return;
            };
            self.em.cbuf = v;
        }
        let mut buf = std::mem::take(&mut self.em.cbuf);
        for (dst, &s) in buf.iter_mut().zip(src).take(n) {
            *dst = Complex::new(s, 0.0);
        }
        self.poisson_solve_torus_inplace(&mut buf, &mut fft);
        for a in 0..self.dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                self.em.e[a * n + i] -= buf[ip].re - buf[i].re;
            }
        }
        self.em.cbuf = buf;
        self.fft = Some(fft);
    }

    /// Densidad de la materia para la ley de Gauss (f64).
    pub(crate) fn matter_density_f64(&self, i: usize) -> f64 {
        if self.sw.active {
            return self.sw_density(i);
        }
        let stride = self.stride();
        let b = i * stride;
        if b + stride > self.buffer_read.len() {
            return 0.0;
        }
        let mut e = 0.0f64;
        for &v in &self.buffer_read[b..b + stride] {
            let vf = v as f64;
            e += vf * vf;
        }
        e
    }

    /// Inicializa E con la ley de Gauss de la materia (y de las cargas externas) y pone A = 0.
    pub(crate) fn em_init_gauss(&mut self) {
        if !self.ensure_em_full_buffers() {
            return;
        }
        let n = self.n;
        self.em.e.fill(0.0);
        self.em.a.fill(0.0);
        let q = self.em.q;
        let Some(mut src) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
            return;
        };
        for (i, dst) in src.iter_mut().enumerate() {
            *dst = q * self.matter_density_f64(i);
        }
        if self.em.has_ext {
            for (s, &r) in src.iter_mut().zip(&self.em.rho_ext).take(n) {
                *s += r;
            }
        }
        self.em_add_gradient_field(&src);
        self.em.invalidate_phases();
    }

    pub(crate) fn em_gauss_residual(&self) -> f64 {
        let n = self.n;
        if self.em.e.len() < self.dim * n || self.em.rho_ext.len() < n {
            return 0.0;
        }
        let q = self.em.q;
        let mut rho_mean = 0.0;
        let mut ext_mean = 0.0;
        for i in 0..n {
            rho_mean += self.matter_density_f64(i);
            ext_mean += self.em.rho_ext[i];
        }
        rho_mean /= n as f64;
        ext_mean /= n as f64;
        let mut worst = 0.0f64;
        for i in 0..n {
            let mut div = 0.0;
            for a in 0..self.dim {
                let im = self.nb(i, a, -1);
                div += self.em.e[a * n + i] - self.em.e[a * n + im];
            }
            let r = div - q * (self.matter_density_f64(i) - rho_mean) - (self.em.rho_ext[i] - ext_mean);
            worst = crate::util::max_propagating_nan(worst, r.abs());
        }
        worst
    }

    /// Transformación gauge aleatoria para el campo de Higgs no abeliano:
    /// - modo 2 (doblete SU(2)×U(1)_Y): Φ, Π → e^{iqχ} Ω Φ, U → Ω(r+â) U Ω(r)†, Ẽ → Ad(Ω) Ẽ,
    ///   A → A + χ(r+â) − χ(r), G_ref^{SU(2)} → Ad(Ω) G_ref^{SU(2)}.
    /// - modo 3 (adjunto SU(2)): Φ, Π → Ad(Ω) Φ, U → Ω(r+â) U Ω(r)†, Ẽ → Ad(Ω) Ẽ,
    ///   G_ref → Ad(Ω) G_ref.
    pub(super) fn apply_higgs_nonabelian_gauge(&mut self, amplitude: f32, seed: u32) {
        if !amplitude.is_finite() || (self.higgs.mode != 2 && self.higgs.mode != 3) {
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let ng = self.ym.ng;
        if self.ym.n != 2 || ng != 3 || self.ym.u.len() < 8 * dim * n || self.ym.e.len() < 3 * dim * n {
            return;
        }
        let amp = amplitude as f64;
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x4166_6A06);
        let Some(mut omegas) = crate::util::try_alloc_vec(n, crate::sun::Mat::identity(2)) else {
            self.set_message("Memoria insuficiente para la transformación gauge.");
            return;
        };
        for slot in &mut omegas {
            *slot = self.ym.alg.exp_minus_i(&[-amp * rng.gauss(), -amp * rng.gauss(), -amp * rng.gauss()]);
        }
        let mut tmp = [0.0f64; 8];
        if self.higgs.mode == 2 {
            if !self.ensure_em_buffers() || self.em.a.len() < dim * n {
                return;
            }
            if self.higgs.phi.len() < 4 * n || self.higgs.pi.len() < 4 * n {
                return;
            }
            let Some(mut chi) = crate::util::try_alloc_vec(n, 0.0f64) else {
                self.set_message("Memoria insuficiente para la transformación gauge.");
                return;
            };
            for slot in &mut chi {
                *slot = amp * rng.gauss();
            }
            let q = self.em.q;
            let rot_doublet = |buf: &mut [f64]| {
                for (i, (&om, &ch)) in omegas.iter().zip(&chi).enumerate() {
                    let ph = Complex::from_polar(1.0, q * ch);
                    let v = [
                        Complex::new(buf[4 * i], buf[4 * i + 1]) * ph,
                        Complex::new(buf[4 * i + 2], buf[4 * i + 3]) * ph,
                        Complex::new(0.0, 0.0),
                    ];
                    let r = om.apply(&v);
                    buf[4 * i] = r[0].re;
                    buf[4 * i + 1] = r[0].im;
                    buf[4 * i + 2] = r[1].re;
                    buf[4 * i + 3] = r[1].im;
                }
            };
            rot_doublet(&mut self.higgs.phi);
            rot_doublet(&mut self.higgs.pi);
            if self.higgs.has_pins && self.higgs.pin_val.len() >= 4 * n {
                rot_doublet(&mut self.higgs.pin_val);
            }
            for a in 0..dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    self.em.a[a * n + i] += chi[ip] - chi[i];
                }
            }
            if self.higgs.g_ref.len() >= 4 * n {
                for (i, om) in omegas.iter().enumerate() {
                    let x = self.ym.alg.combine(&self.higgs.g_ref[4 * i..4 * i + 3]);
                    let ad = om.mul(&x).mul_dag(om);
                    self.ym.alg.components(&ad, &mut tmp);
                    self.higgs.g_ref[4 * i..4 * i + 3].copy_from_slice(&tmp[..3]);
                }
            }
        } else {
            if self.higgs.phi.len() < 3 * n || self.higgs.pi.len() < 3 * n {
                return;
            }
            let alg = &self.ym.alg;
            let rot_adj = |buf: &mut [f64], tmp: &mut [f64; 8]| {
                for (i, om) in omegas.iter().enumerate() {
                    let x = alg.combine(&buf[3 * i..3 * i + 3]);
                    let ad = om.mul(&x).mul_dag(om);
                    alg.components(&ad, tmp);
                    buf[3 * i..3 * i + 3].copy_from_slice(&tmp[..3]);
                }
            };
            rot_adj(&mut self.higgs.phi, &mut tmp);
            rot_adj(&mut self.higgs.pi, &mut tmp);
            if self.higgs.has_pins && self.higgs.pin_val.len() >= 3 * n {
                rot_adj(&mut self.higgs.pin_val, &mut tmp);
            }
            if self.higgs.g_ref.len() >= 3 * n {
                rot_adj(&mut self.higgs.g_ref, &mut tmp);
            }
        }
        for a in 0..dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                let l = a * n + i;
                let u = omegas[ip].mul(&self.ym.link(l)).mul_dag(&omegas[i]);
                self.ym.set_link(l, &u);
                let x = self.ym.alg.combine(&self.ym.e[l * 3..l * 3 + 3]);
                let ad = omegas[i].mul(&x).mul_dag(&omegas[i]);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.e[l * 3..l * 3 + 3].copy_from_slice(&tmp[..3]);
            }
        }
        self.em.invalidate_phases();
    }
}
