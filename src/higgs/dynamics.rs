//! Integrador leapfrog abeliano/doblete/adjunto, ley de Gauss, energía y detección de vórtices.

use crate::sun::{quat_conj, quat_exp_minus_i, quat_load, quat_mul, quat_store, C};
use crate::util::{cx, max_propagating_nan};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;

impl QuantumSpacetimeUniverse {
    // ------------------------------------------------------------------ paso

    /// Un paso del Higgs con s subpasos (la materia queda en pausa).
    pub(crate) fn higgs_step(&mut self) {
        let s = self.em.substeps.max(1);
        let dt = 1.0 / s as f64;
        for _ in 0..s {
            if self.bos.record {
                self.bos_record_substep();
            }
            match self.higgs.mode {
                1 => self.higgs_abelian_substep(dt),
                2 => self.higgs_doublet_substep(dt),
                3 => self.higgs_adjoint_substep(dt),
                _ => {}
            }
        }
        if self.bos.record {
            self.bos_record_step();
        }
        if self.higgs.mode >= 2 {
            self.ym.reunitarize_periodic(self.dim * self.n);
        }
        self.em.invalidate_phases();
        self.t = self.t.wrapping_add(1);
    }

    fn higgs_apply_pins(&mut self) {
        if !self.higgs.has_pins {
            return;
        }
        let nf = self.higgs.nf;
        let need_nf = self.n.saturating_mul(nf);
        if nf == 0
            || self.higgs.pinned.len() < self.n
            || self.higgs.pin_val.len() < need_nf
            || self.higgs.phi.len() < need_nf
            || self.higgs.pi.len() < need_nf
        {
            return;
        }
        for i in 0..self.n {
            match self.higgs.pinned[i] {
                0 => {}
                1 => {
                    for k in 0..nf {
                        self.higgs.phi[i * nf + k] = self.higgs.pin_val[i * nf + k];
                        self.higgs.pi[i * nf + k] = 0.0;
                    }
                }
                _ => {
                    // solo la fase (abeliano): φ = |φ|·u con u fijo y π paralelo a u
                    let (ur, ui) = (self.higgs.pin_val[2 * i], self.higgs.pin_val[2 * i + 1]);
                    let a = (self.higgs.phi[2 * i] * ur + self.higgs.phi[2 * i + 1] * ui).max(0.0);
                    self.higgs.phi[2 * i] = a * ur;
                    self.higgs.phi[2 * i + 1] = a * ui;
                    let p = self.higgs.pi[2 * i] * ur + self.higgs.pi[2 * i + 1] * ui;
                    self.higgs.pi[2 * i] = p * ur;
                    self.higgs.pi[2 * i + 1] = p * ui;
                }
            }
        }
    }

    fn higgs_abelian_substep(&mut self, dt: f64) {
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        let n_planes = if dim == 2 { 1 } else { 3 };
        if self.em.e.len() < links
            || self.em.a.len() < links
            || self.higgs.phi.len() < 2 * n
            || self.higgs.pi.len() < 2 * n
            || (self.higgs.has_pins && self.higgs.pinned.len() < n)
        {
            return;
        }
        let q = self.higgs_q();
        let c2 = self.higgs_c2();
        let v2 = self.higgs.v * self.higgs.v;
        let lam = self.higgs.lambda;
        let damp = 1.0 - self.em.eta;
        if !self.higgs_refresh_phases() {
            return;
        }
        let mut plaq = std::mem::take(&mut self.higgs.plaq_buf);
        if !crate::util::try_resize_vec(&mut plaq, n_planes * n, 0.0) {
            self.higgs.plaq_buf = plaq;
            return;
        }
        let ph = std::mem::take(&mut self.higgs.ph);
        let phi = std::mem::take(&mut self.higgs.phi);
        let mut pi = std::mem::take(&mut self.higgs.pi);
        // π ← π + Δt·[c²·Σ_a (e^{−iqA_a(r)}φ(r+â) + e^{iqA_a(r−â)}φ(r−â) − 2φ) − 2λ(|φ|² − v²)φ]
        let dd = 2.0 * dim as f64;
        for i in 0..n {
            let (xr, xi) = (phi[2 * i], phi[2 * i + 1]);
            let (mut lr, mut li) = (-dd * xr, -dd * xi);
            for a in 0..dim {
                let ip = self.nb(i, a, 1);
                let im = self.nb(i, a, -1);
                let l = a * n + i;
                let (c, s) = (ph[2 * l], ph[2 * l + 1]);
                let (yr, yi) = (phi[2 * ip], phi[2 * ip + 1]);
                lr += c * yr + s * yi;
                li += c * yi - s * yr;
                let l2 = a * n + im;
                let (c2_, s2_) = (ph[2 * l2], ph[2 * l2 + 1]);
                let (zr, zi) = (phi[2 * im], phi[2 * im + 1]);
                lr += c2_ * zr - s2_ * zi;
                li += c2_ * zi + s2_ * zr;
            }
            let m2 = xr * xr + xi * xi - v2;
            pi[2 * i] = (pi[2 * i] + dt * (c2 * lr - 2.0 * lam * m2 * xr + 0.5 * self.higgs.bias)) * damp;
            pi[2 * i + 1] = (pi[2 * i + 1] + dt * (c2 * li - 2.0 * lam * m2 * xi)) * damp;
        }
        // E_a ← E_a + Δt·[κ·rot B − q·J_a], J_a = 2c²·Im(φ*(r)·e^{−iqA_a(r)}·φ(r+â))
        // `higgs_curl_from_plaq` solo lee `plaq`, así que `self.em.e[l]` se actualiza in-place.
        self.higgs_fill_plaq(&mut plaq);
        for a in 0..dim {
            for i in 0..n {
                let l = a * n + i;
                let ip = self.nb(i, a, 1);
                let (c, s) = (ph[2 * l], ph[2 * l + 1]);
                let (xr, xi) = (phi[2 * i], phi[2 * i + 1]);
                let (yr, yi) = (phi[2 * ip], phi[2 * ip + 1]);
                let (wr, wi) = (c * yr + s * yi, c * yi - s * yr);
                let j = 2.0 * c2 * (xr * wi - xi * wr);
                let curl = self.higgs_curl_from_plaq(&plaq, i, a);
                self.em.e[l] = (self.em.e[l] + dt * (curl - q * j)) * damp;
            }
        }
        self.higgs.plaq_buf = plaq;
        let mut phi = phi;
        for k in 0..2 * n {
            phi[k] += dt * pi[k];
        }
        for l in 0..links {
            self.em.a[l] -= dt * self.em.e[l];
        }
        self.em.invalidate_phases();
        self.higgs.phi = phi;
        self.higgs.pi = pi;
        self.higgs.ph = ph;
        self.higgs_apply_pins();
    }

    /// Multiplicación directa 2×2 `U·v` sobre el enlace SU(2) `l` sin materializar `Mat` 3×3.
    #[inline(always)]
    fn su2_apply_link(&self, l: usize, v: [C; 2]) -> [C; 2] {
        let m = &self.ym.u[8 * l..8 * l + 8];
        let u00 = cx(m[0], m[1]);
        let u01 = cx(m[2], m[3]);
        let u10 = cx(m[4], m[5]);
        let u11 = cx(m[6], m[7]);
        [u00 * v[0] + u01 * v[1], u10 * v[0] + u11 * v[1]]
    }

    /// Multiplicación directa 2×2 `U†·v` sobre el enlace SU(2) `l` sin materializar `Mat` 3×3.
    #[inline(always)]
    fn su2_apply_link_dag(&self, l: usize, v: [C; 2]) -> [C; 2] {
        let m = &self.ym.u[8 * l..8 * l + 8];
        let u00 = cx(m[0], -m[1]);
        let u01 = cx(m[2], -m[3]);
        let u10 = cx(m[4], -m[5]);
        let u11 = cx(m[6], -m[7]);
        [u00 * v[0] + u10 * v[1], u01 * v[0] + u11 * v[1]]
    }

    /// e^{−iqA_a(r)}·U_a(r)†·Φ(r+â) para el doblete (aritmética directa 2×2 sin `Mat` 3×3).
    #[inline(always)]
    fn doublet_w(&self, i: usize, a: usize, phi: &[f64]) -> [C; 2] {
        let n = self.n;
        let ip = self.nb(i, a, 1);
        let l = a * n + i;
        let v = [cx(phi[4 * ip], phi[4 * ip + 1]), cx(phi[4 * ip + 2], phi[4 * ip + 3])];
        let w = self.su2_apply_link_dag(l, v);
        let e = cx(self.higgs.ph[2 * l], -self.higgs.ph[2 * l + 1]);
        [w[0] * e, w[1] * e]
    }

    pub(crate) fn higgs_doublet_substep(&mut self, dt: f64) {
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        let n_planes = if dim == 2 { 1 } else { 3 };
        if self.em.e.len() < links
            || self.em.a.len() < links
            || self.higgs.phi.len() < 4 * n
            || self.higgs.pi.len() < 4 * n
            || self.ym.e.len() < 3 * links
            || self.ym.u.len() < 8 * links
            || self.ym.force.len() < 3 * links
            || (self.higgs.has_pins && self.higgs.pinned.len() < n)
            || (self.higgs.has_frozen && self.higgs.frozen_link.len() < links)
        {
            return;
        }
        let q = self.higgs_q();
        let c2 = self.higgs_c2();
        let g2 = self.higgs.g * self.higgs.g;
        let v2 = self.higgs.v * self.higgs.v;
        let lam = self.higgs.lambda;
        let damp = 1.0 - self.em.eta;
        if !self.higgs_refresh_phases() {
            return;
        }
        let mut w_cache = std::mem::take(&mut self.higgs.work_buf);
        let mut plaq = std::mem::take(&mut self.higgs.plaq_buf);
        if !crate::util::try_resize_vec(&mut w_cache, 4 * links, 0.0)
            || !crate::util::try_resize_vec(&mut plaq, n_planes * n, 0.0)
        {
            self.higgs.plaq_buf = plaq;
            self.higgs.work_buf = w_cache;
            return;
        }
        let phi = std::mem::take(&mut self.higgs.phi);
        let mut pi = std::mem::take(&mut self.higgs.pi);
        let dd = 2.0 * dim as f64;
        for i in 0..n {
            let x = [cx(phi[4 * i], phi[4 * i + 1]), cx(phi[4 * i + 2], phi[4 * i + 3])];
            let mut lap = [x[0] * (-dd), x[1] * (-dd)];
            for a in 0..dim {
                let l = a * n + i;
                let w = self.doublet_w(i, a, &phi);
                w_cache[4 * l] = w[0].re;
                w_cache[4 * l + 1] = w[0].im;
                w_cache[4 * l + 2] = w[1].re;
                w_cache[4 * l + 3] = w[1].im;
                // e^{+iqA_a(r−â)}·U_a(r−â)·Φ(r−â)
                let im = self.nb(i, a, -1);
                let l2 = a * n + im;
                let z = self.su2_apply_link(
                    l2,
                    [cx(phi[4 * im], phi[4 * im + 1]), cx(phi[4 * im + 2], phi[4 * im + 3])],
                );
                let e = cx(self.higgs.ph[2 * l2], self.higgs.ph[2 * l2 + 1]);
                lap[0] += w[0] + z[0] * e;
                lap[1] += w[1] + z[1] * e;
            }
            let m2 = x[0].norm_sqr() + x[1].norm_sqr() - v2;
            for k in 0..2 {
                let f = lap[k] * c2 - x[k] * (2.0 * lam * m2);
                pi[4 * i + 2 * k] = (pi[4 * i + 2 * k] + dt * f.re) * damp;
                pi[4 * i + 2 * k + 1] = (pi[4 * i + 2 * k + 1] + dt * f.im) * damp;
            }
        }
        // fuerzas sobre los enlaces con los campos en t (plaquetas U(1) precalculadas y W reutilizado)
        self.ym_compute_force();
        self.higgs_fill_plaq(&mut plaq);
        for a in 0..dim {
            for i in 0..n {
                let l = a * n + i;
                let w0 = cx(w_cache[4 * l], w_cache[4 * l + 1]);
                let w1 = cx(w_cache[4 * l + 2], w_cache[4 * l + 3]);
                let x0c = cx(phi[4 * i], -phi[4 * i + 1]);
                let x1c = cx(phi[4 * i + 2], -phi[4 * i + 3]);
                // J^c = 2c²·Im(Φ†·T^c·w) con T^c = σ_c/2 en forma cerrada sin `sparse`; J^B = 2c²·Im(Φ†·w)
                let p00 = x0c * w0;
                let p11 = x1c * w1;
                let p01 = x0c * w1;
                let p10 = x1c * w0;
                let jb = p00.im + p11.im;
                let jt = [
                    c2 * (p01.im + p10.im),
                    c2 * (p10.re - p01.re),
                    c2 * (p00.im - p11.im),
                ];
                for (c, &jtc) in jt.iter().enumerate() {
                    let o = l * 3 + c;
                    self.ym.e[o] = (self.ym.e[o] + dt * (self.ym.force[o] - g2 * jtc)) * damp;
                }
                let curl = self.higgs_curl_from_plaq(&plaq, i, a);
                self.em.e[l] = (self.em.e[l] + dt * (curl - q * 2.0 * c2 * jb)) * damp;
            }
        }
        self.higgs.plaq_buf = plaq;
        self.higgs.work_buf = w_cache;
        let mut phi = phi;
        for k in 0..4 * n {
            phi[k] += dt * pi[k];
        }
        for l in 0..links {
            self.em.a[l] -= dt * self.em.e[l];
        }
        self.em.invalidate_phases();
        self.higgs_su2_link_update(dt);
        self.higgs.phi = phi;
        self.higgs.pi = pi;
        self.higgs_apply_pins();
    }

    /// U ← U·exp(−iΔt·Ẽ·T) en todos los enlaces que no estén congelados.
    fn higgs_su2_link_update(&mut self, dt: f64) {
        let links = self.dim * self.n;
        if self.ym.n == 2 {
            for l in 0..links {
                if self.higgs.has_frozen && self.higgs.frozen_link[l] != 0 {
                    continue;
                }
                let th = [self.ym.e[l * 3] * dt, self.ym.e[l * 3 + 1] * dt, self.ym.e[l * 3 + 2] * dt];
                let m = &mut self.ym.u[8 * l..8 * l + 8];
                let un = quat_mul(&quat_load(m), &quat_exp_minus_i(&th));
                quat_store(&un, m);
            }
            return;
        }
        let ng = self.ym.ng;
        let mut th = [0.0f64; 8];
        for l in 0..links {
            if self.higgs.has_frozen && self.higgs.frozen_link[l] != 0 {
                continue;
            }
            for (c, thc) in th.iter_mut().enumerate().take(ng) {
                *thc = self.ym.e[l * ng + c] * dt;
            }
            let ex = self.ym.alg.exp_minus_i(&th[..ng]);
            let u = self.ym.link(l).mul(&ex);
            self.ym.set_link(l, &u);
        }
    }

    /// Rotación adjunta SU(2) en cuaterniones: U†·(v·T)·U (componentes).
    #[inline(always)]
    fn adjoint_rot_dag(&self, l: usize, v: &[f64]) -> [f64; 3] {
        let q = quat_load(&self.ym.u[8 * l..8 * l + 8]);
        let r = quat_mul(&quat_mul(&quat_conj(&q), &[0.0, v[0], v[1], v[2]]), &q);
        [r[1], r[2], r[3]]
    }

    /// Rotación adjunta SU(2) en cuaterniones: U·(v·T)·U† (componentes).
    #[inline(always)]
    fn adjoint_rot(&self, l: usize, v: &[f64]) -> [f64; 3] {
        let q = quat_load(&self.ym.u[8 * l..8 * l + 8]);
        let r = quat_mul(&quat_mul(&q, &[0.0, v[0], v[1], v[2]]), &quat_conj(&q));
        [r[1], r[2], r[3]]
    }

    pub(crate) fn higgs_adjoint_substep(&mut self, dt: f64) {
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        if self.higgs.phi.len() < 3 * n
            || self.higgs.pi.len() < 3 * n
            || self.ym.e.len() < 3 * links
            || self.ym.u.len() < 8 * links
            || self.ym.force.len() < 3 * links
            || (self.higgs.has_pins && self.higgs.pinned.len() < n)
            || (self.higgs.has_frozen && self.higgs.frozen_link.len() < links)
        {
            return;
        }
        let c2 = self.higgs_c2();
        let g2 = self.higgs.g * self.higgs.g;
        let v2 = self.higgs.v * self.higgs.v;
        let lam = self.higgs.lambda;
        let damp = 1.0 - self.em.eta;
        let phi = std::mem::take(&mut self.higgs.phi);
        let mut pi = std::mem::take(&mut self.higgs.pi);
        // Precalcular X = U_a(r)†·Φ(r+â)·U_a(r) una sola vez por enlace
        let mut x_cache = std::mem::take(&mut self.higgs.work_buf);
        if !crate::util::try_resize_vec(&mut x_cache, 3 * dim * n, 0.0) {
            self.higgs.work_buf = x_cache;
            self.higgs.phi = phi;
            self.higgs.pi = pi;
            return;
        }
        for a in 0..dim {
            for i in 0..n {
                let l = a * n + i;
                let ip = self.nb(i, a, 1);
                let xv = self.adjoint_rot_dag(l, &phi[3 * ip..3 * ip + 3]);
                x_cache[3 * l..3 * l + 3].copy_from_slice(&xv);
            }
        }
        let dd = 2.0 * dim as f64;
        for i in 0..n {
            if self.higgs.has_pins && self.higgs.pinned[i] != 0 {
                continue;
            }
            let mut lap = [-dd * phi[3 * i], -dd * phi[3 * i + 1], -dd * phi[3 * i + 2]];
            for a in 0..dim {
                let l = a * n + i;
                for c in 0..3 {
                    lap[c] += x_cache[3 * l + c];
                }
                // U_a(r−â)·Φ(r−â)·U_a(r−â)†
                let im = self.nb(i, a, -1);
                let yv = self.adjoint_rot(a * n + im, &phi[3 * im..3 * im + 3]);
                for c in 0..3 {
                    lap[c] += yv[c];
                }
            }
            let m2 = phi[3 * i] * phi[3 * i] + phi[3 * i + 1] * phi[3 * i + 1] + phi[3 * i + 2] * phi[3 * i + 2] - v2;
            for c in 0..3 {
                pi[3 * i + c] = (pi[3 * i + c] + dt * (c2 * lap[c] - lam * m2 * phi[3 * i + c])) * damp;
            }
        }
        self.ym_compute_force();
        for a in 0..dim {
            for i in 0..n {
                let l = a * n + i;
                if self.higgs.has_frozen && self.higgs.frozen_link[l] != 0 {
                    for c in 0..3 {
                        self.ym.e[l * 3 + c] = 0.0;
                    }
                    continue;
                }
                let x = &x_cache[3 * l..3 * l + 3];
                let f = &phi[3 * i..3 * i + 3];
                // J^c = 2c²·Im Tr(T^c·[X, Φ]) = c²·(x × φ)^c
                let j = [
                    c2 * (x[1] * f[2] - x[2] * f[1]),
                    c2 * (x[2] * f[0] - x[0] * f[2]),
                    c2 * (x[0] * f[1] - x[1] * f[0]),
                ];
                for (c, &jc) in j.iter().enumerate() {
                    let o = l * 3 + c;
                    self.ym.e[o] = (self.ym.e[o] + dt * (self.ym.force[o] - g2 * jc)) * damp;
                }
            }
        }
        self.higgs.work_buf = x_cache;
        let mut phi = phi;
        for k in 0..3 * n {
            phi[k] += dt * pi[k];
        }
        self.higgs_su2_link_update(dt);
        self.higgs.phi = phi;
        self.higgs.pi = pi;
        self.higgs_apply_pins();
    }

    // ------------------------------------------------------------------ Gauss

    /// Ley de Gauss en la celda i: abeliano → [div E + 2q·Im(φ*π)]; doblete → [G^1, G^2, G^3, G_B];
    /// adjunto → G^c = [cov-div Ẽ]^c − g²·(φ × π)^c.
    /// Variante de `higgs_gauss_at` que acepta cargas electrodébiles SM precomputadas `(ρ_Y, ρ₂)`
    /// para evitar evaluar `sm_charges_at` dos veces por celda en Gauss de SM completo (P2-10).
    pub(crate) fn higgs_gauss_at_with_sm(&self, i: usize, sm_ew: Option<(f64, [f64; 3])>, out: &mut [f64]) {
        let n = self.n;
        match self.higgs.mode {
            1 => {
                let mut div = 0.0;
                for a in 0..self.dim {
                    div += self.em.e[a * n + i] - self.em.e[a * n + self.nb(i, a, -1)];
                }
                let (xr, xi) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
                let (pr, pim) = (self.higgs.pi[2 * i], self.higgs.pi[2 * i + 1]);
                out[0] = div + 2.0 * self.higgs_q() * (xr * pim - xi * pr);
            }
            2 => {
                self.ym_covdiv_at(i, out);
                let x = [cx(self.higgs.phi[4 * i], self.higgs.phi[4 * i + 1]), cx(self.higgs.phi[4 * i + 2], self.higgs.phi[4 * i + 3]), cx(0.0, 0.0)];
                let p = [cx(self.higgs.pi[4 * i], self.higgs.pi[4 * i + 1]), cx(self.higgs.pi[4 * i + 2], self.higgs.pi[4 * i + 3]), cx(0.0, 0.0)];
                let g2 = self.higgs.g * self.higgs.g;
                for (c, outc) in out.iter_mut().enumerate().take(3) {
                    let mut s = cx(0.0, 0.0);
                    for &(r, cc, t) in &self.ym.alg.sparse[c] {
                        s += x[r].conj() * t * p[cc];
                    }
                    *outc += 2.0 * g2 * s.im;
                }
                let mut div = 0.0;
                for a in 0..self.dim {
                    div += self.em.e[a * n + i] - self.em.e[a * n + self.nb(i, a, -1)];
                }
                let s = (x[0].conj() * p[0] + x[1].conj() * p[1]).im;
                out[3] = div + 2.0 * self.higgs_q() * s;
                if self.sm.active {
                    // fermiones del modelo estándar (§2.21): −g²·ρ₂ y −Σ g′Y_f·|ψ_f|²
                    let (ry, r2) = match sm_ew {
                        Some(v) => v,
                        None => {
                            let (ry, r2, _) = self.sm_charges_at_masked(i, false);
                            (ry, r2)
                        }
                    };
                    for (outc, &r2c) in out.iter_mut().zip(&r2) {
                        *outc -= g2 * r2c;
                    }
                    out[3] -= ry;
                }
            }
            3 => {
                self.ym_covdiv_at(i, out);
                let f = &self.higgs.phi[3 * i..3 * i + 3];
                let p = &self.higgs.pi[3 * i..3 * i + 3];
                let g2 = self.higgs.g * self.higgs.g;
                out[0] -= g2 * (f[1] * p[2] - f[2] * p[1]);
                out[1] -= g2 * (f[2] * p[0] - f[0] * p[2]);
                out[2] -= g2 * (f[0] * p[1] - f[1] * p[0]);
            }
            _ => {}
        }
    }

    pub(crate) fn higgs_gauss_at(&self, i: usize, out: &mut [f64]) {
        self.higgs_gauss_at_with_sm(i, None, out);
    }

    /// Σ_a [Ẽ_a(r) − Ad(U_a(r−â))·Ẽ_a(r−â)] (sin materia).
    pub(crate) fn ym_covdiv_at(&self, i: usize, out: &mut [f64]) {
        self.ym_field_covdiv_at(&self.ym, i, out);
    }

    pub(crate) fn higgs_gauss_width(&self) -> usize {
        match self.higgs.mode {
            1 => 1,
            2 => 4,
            _ => 3,
        }
    }

    pub(crate) fn higgs_gauss_ready(&self) -> bool {
        let n = self.n;
        let links = self.dim * n;
        match self.higgs.mode {
            1 => self.higgs.phi.len() >= 2 * n && self.higgs.pi.len() >= 2 * n && self.em.e.len() >= links,
            2 => {
                self.higgs.phi.len() >= 4 * n
                    && self.higgs.pi.len() >= 4 * n
                    && self.em.e.len() >= links
                    && self.ym.e.len() >= links * self.ym.ng
            }
            3 => self.higgs.phi.len() >= 3 * n && self.higgs.pi.len() >= 3 * n && self.ym.e.len() >= links * self.ym.ng,
            _ => false,
        }
    }

    /// Guarda la ley de Gauss actual como referencia (tras sembrar un estado).
    pub(crate) fn higgs_store_gauss_ref(&mut self) {
        if !self.higgs_gauss_ready() {
            return;
        }
        let n = self.n;
        let w = self.higgs_gauss_width();
        let mut g = std::mem::take(&mut self.higgs.g_ref);
        if !crate::util::try_resize_vec(&mut g, w * n, 0.0) {
            self.higgs.g_ref = g;
            return;
        }
        g.truncate(w * n);
        let mut tmp = [0.0f64; 8];
        for i in 0..n {
            self.higgs_gauss_at(i, &mut tmp);
            g[i * w..(i + 1) * w].copy_from_slice(&tmp[..w]);
        }
        self.higgs.g_ref = g;
    }

    pub(crate) fn higgs_gauss_residual_parts(&self) -> [f64; 2] {
        let w = self.higgs_gauss_width();
        if !self.higgs_gauss_ready() || self.higgs.g_ref.len() < w.saturating_mul(self.n) {
            return [0.0, 0.0];
        }
        let mut tmp = [0.0f64; 8];
        let mut worst = [0.0f64; 2];
        for i in 0..self.n {
            self.higgs_gauss_at(i, &mut tmp);
            for (c, &tc) in tmp.iter().enumerate().take(w) {
                let d = (tc - self.higgs.g_ref[i * w + c]).abs();
                let k = if self.higgs.mode == 2 && c == 3 { 1 } else { 0 };
                worst[k] = max_propagating_nan(worst[k], d);
            }
        }
        worst
    }

    // ------------------------------------------------------------------ energía

    /// |D_aφ|² del enlace (a, r) (abeliano y doblete).
    pub(crate) fn higgs_grad2(&self, i: usize, a: usize) -> f64 {
        let n = self.n;
        let ip = self.nb(i, a, 1);
        let l = a * n + i;
        let q = self.higgs_q();
        match self.higgs.mode {
            1 => {
                let (s, c) = (q * self.em.a[l]).sin_cos();
                let (yr, yi) = (self.higgs.phi[2 * ip], self.higgs.phi[2 * ip + 1]);
                let (wr, wi) = (c * yr + s * yi, c * yi - s * yr);
                (wr - self.higgs.phi[2 * i]).powi(2) + (wi - self.higgs.phi[2 * i + 1]).powi(2)
            }
            2 => {
                let v = [
                    cx(self.higgs.phi[4 * ip], self.higgs.phi[4 * ip + 1]),
                    cx(self.higgs.phi[4 * ip + 2], self.higgs.phi[4 * ip + 3]),
                ];
                let w = self.su2_apply_link_dag(l, v);
                let e = C::from_polar(1.0, -q * self.em.a[l]);
                (w[0] * e - cx(self.higgs.phi[4 * i], self.higgs.phi[4 * i + 1])).norm_sqr()
                    + (w[1] * e - cx(self.higgs.phi[4 * i + 2], self.higgs.phi[4 * i + 3])).norm_sqr()
            }
            3 => {
                let x = self.adjoint_rot_dag(l, &self.higgs.phi[3 * ip..3 * ip + 3]);
                (x[0] - self.higgs.phi[3 * i]).powi(2)
                    + (x[1] - self.higgs.phi[3 * i + 1]).powi(2)
                    + (x[2] - self.higgs.phi[3 * i + 2]).powi(2)
            }
            _ => 0.0,
        }
    }

    /// Densidad de energía por celda (enlaces y plaquetas con esquina en la celda) en
    /// `higgs.energy_density`; devuelve la total.
    pub(crate) fn higgs_compute_energy_density(&mut self) -> f64 {
        let n = self.n;
        let dim = self.dim;
        let c2 = self.higgs_c2();
        let v2 = self.higgs.v * self.higgs.v;
        let lam = self.higgs.lambda;
        let q = self.higgs_q();
        let kap = self.em.kappa;
        let nf = self.higgs.nf;
        let inv_g2 = if self.higgs.mode >= 2 && self.higgs.g.abs() > 1e-15 { 1.0 / (self.higgs.g * self.higgs.g) } else { 0.0 };
        let mut dens = std::mem::take(&mut self.higgs.energy_density);
        if !crate::util::try_resize_vec(&mut dens, n, 0.0) {
            self.higgs.energy_density = dens;
            return 0.0;
        }
        dens.truncate(n);
        let mut total = 0.0;
        for (i, d_cell) in dens.iter_mut().enumerate().take(n) {
            let mut e = 0.0;
            let p2: f64 = self.higgs.pi[nf * i..nf * (i + 1)].iter().map(|v| v * v).sum();
            let f2: f64 = self.higgs.phi[nf * i..nf * (i + 1)].iter().map(|v| v * v).sum();
            let mut grad = 0.0;
            for a in 0..dim {
                grad += self.higgs_grad2(i, a);
            }
            if self.higgs.mode == 3 {
                e += 0.5 * p2 + 0.5 * c2 * grad + 0.25 * lam * (f2 - v2).powi(2);
            } else {
                e += p2 + c2 * grad + lam * (f2 - v2).powi(2);
                if self.higgs.mode == 1 && self.higgs.bias != 0.0 {
                    e -= self.higgs.bias * self.higgs.phi[2 * i];
                }
            }
            // U(1)
            if self.higgs.mode <= 2 {
                for a in 0..dim {
                    e += 0.5 * self.em.e[a * n + i].powi(2);
                    for b in (a + 1)..dim {
                        let bb = self.higgs_bt(i, a, b);
                        e += if self.em.compact && q.abs() > 1e-15 { kap * (1.0 - (q * bb).cos()) / (q * q) } else { 0.5 * kap * bb * bb };
                    }
                }
            }
            // SU(2), normalizada con 1/g²
            if self.higgs.mode >= 2 {
                let mut eg = 0.0;
                for a in 0..dim {
                    for c in 0..3 {
                        eg += 0.5 * self.ym.e[(a * n + i) * 3 + c].powi(2);
                    }
                    for b in (a + 1)..dim {
                        // En SU(2) Re Tr(P_ab) = 2·q₀: el cuaternión de 32 B evita construir 4 `Mat` 3×3 (P2-10).
                        eg += 2.0 * kap * (2.0 - 2.0 * self.ym_plaq_quat(i, a, b)[0]);
                    }
                }
                e += inv_g2 * eg;
            }
            *d_cell = e as f32;
            total += e;
        }
        self.higgs.energy_density = dens;
        total
    }

    // ------------------------------------------------------------------ vórtices

    /// Número de vórtice invariante gauge de la plaqueta xy en r (abeliano).
    pub(crate) fn higgs_winding(&self, i: usize) -> i32 {
        let n = self.n;
        let q = self.higgs_q();
        let ix = self.nb(i, 0, 1);
        let iy = self.nb(i, 1, 1);
        let ixy = self.nb(ix, 1, 1);
        let f = |k: usize| cx(self.higgs.phi[2 * k], self.higgs.phi[2 * k + 1]);
        // arg(φ*(r)·e^{−iqA_a(r)}·φ(r+â)) para cada borde orientado
        let link = |from: usize, to: usize, l: usize| -> f64 { (f(from).conj() * C::from_polar(1.0, -q * self.em.a[l]) * f(to)).arg() };
        let s = link(i, ix, i) + link(ix, ixy, n + ix) - link(iy, ixy, iy) - link(i, iy, n + i);
        // con la energía compacta, qB solo está definido módulo 2π (la costura del gauge de Landau
        // lleva qB − 2πn): se toma en (−π, π]
        let qb = q * self.higgs_bt(i, 0, 1);
        let qb = if self.em.compact { crate::util::wrap_angle(qb) } else { qb };
        ((s + qb) / (2.0 * PI)).round() as i32
    }
}
