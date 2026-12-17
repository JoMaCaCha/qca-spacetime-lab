//! Evolución temporal, gestión de búferes y saltos gauge del motor de espinores (Dirac 3D / Weyl).

use super::{ld, m4_dag, m4_mul, mass_matrix, st, SpinorWalk, Sub, M4};
use crate::sun::{quat_apply_dag_doublet, quat_apply_doublet, su2_charge_doublet, C};
use crate::util::cx;
use crate::QuantumSpacetimeUniverse;

impl QuantumSpacetimeUniverse {
    /// Amplitudes complejas por celda del motor de espinores.
    #[inline(always)]
    pub(crate) fn sw_namp(&self) -> usize {
        self.sw.ns * self.ncol
    }

    /// Activa el motor con ns componentes (reserva los búferes). Devuelve `false` si excede presupuesto u OOM.
    pub(crate) fn sw_activate(&mut self, ns: usize, weyl: bool) -> bool {
        self.sw.active = true;
        self.sw.ns = ns;
        self.sw.weyl = weyl;
        self.sw.slice = self.dim == 2;
        self.sw.rebuild();
        let ok = self.sw_alloc();
        self.sync_engine();
        ok
    }

    /// Valida presupuesto y pre-asigna `(psi, tmp)` para `ncol` colores sin mutar `self.sw` (P1-4).
    pub(crate) fn sw_try_alloc_for(&mut self, ncol: usize) -> Option<(Vec<f64>, Vec<f64>)> {
        let len = self
            .n
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.sw.ns))
            .and_then(|v| v.checked_mul(ncol.max(1)));
        let bytes = len
            .and_then(|l| l.checked_mul(2 * std::mem::size_of::<f64>()))
            .and_then(|b| {
                self.dim
                    .checked_mul(self.n)
                    .and_then(|ln| ln.checked_mul(2 * std::mem::size_of::<f64>()))
                    .and_then(|pb| b.checked_add(pb))
            });
        if !self.check_mode_budget(bytes, "espinores 3D/Weyl") {
            return None;
        }
        let len = len.unwrap_or(0);
        let (Some(psi), Some(tmp)) = (
            crate::util::try_alloc_vec(len, 0.0f64),
            crate::util::try_alloc_vec(len, 0.0f64),
        ) else {
            self.set_message("Memoria insuficiente para asignar los búferes de espinores 3D/Weyl.");
            return None;
        };
        Some((psi, tmp))
    }

    /// Instala búferes `(psi, tmp)` ya reservados limpiando cachés derivados de `self.sw`.
    pub(crate) fn sw_install_buffers(&mut self, psi: Vec<f64>, tmp: Vec<f64>) {
        self.sw.psi = psi;
        self.sw.tmp = tmp;
        self.sw.energy_buf.clear();
        self.sw.parts.clear();
        self.sw.part_centers.clear();
        self.sw.part_flux.clear();
        self.sw.flux = [0.0; 3];
        self.sw.mass_kind = 0;
        self.sw.mass_cell.clear();
        self.sw.string_winding = 0;
        if self.em.mode == 0 {
            self.sw.ph = Vec::new();
            self.sw.ph_valid = false;
        } else if self.sw.ph.len() != 2 * self.dim * self.n {
            if let Some(ph) = crate::util::try_alloc_vec(2 * self.dim * self.n, 0.0f64) {
                self.sw.ph = ph;
            } else {
                self.sw.ph = Vec::new();
            }
            self.sw.ph_valid = false;
        }
    }

    pub(crate) fn sw_alloc(&mut self) -> bool {
        let len = self
            .n
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.sw.ns))
            .and_then(|v| v.checked_mul(self.ncol.max(1)));
        let bytes = len
            .and_then(|l| l.checked_mul(2 * std::mem::size_of::<f64>()))
            .and_then(|b| {
                self.dim
                    .checked_mul(self.n)
                    .and_then(|ln| ln.checked_mul(2 * std::mem::size_of::<f64>()))
                    .and_then(|pb| b.checked_add(pb))
            });
        if !self.check_mode_budget(bytes, "espinores 3D/Weyl") {
            if self.scenario == 3 || (self.scenario == 2 && self.dim == 3) {
                self.rollback_to_scenario_zero();
            } else {
                self.sw = SpinorWalk::new();
                if self.scenario == 2 && self.dim == 2 {
                    self.nc = 2;
                }
                self.sync_engine();
            }
            return false;
        }
        let len = len.unwrap_or(0);
        // Liberar primero los búferes previos para no duplicar el pico de RAM al cambiar color/malla.
        self.sw.psi = Vec::new();
        self.sw.tmp = Vec::new();
        let (Some(psi), Some(tmp)) = (
            crate::util::try_alloc_vec(len, 0.0f64),
            crate::util::try_alloc_vec(len, 0.0f64),
        ) else {
            self.set_message("Memoria insuficiente para asignar los búferes de espinores 3D/Weyl.");
            if self.scenario == 3 || (self.scenario == 2 && self.dim == 3) {
                self.rollback_to_scenario_zero();
            } else {
                self.sw = SpinorWalk::new();
                if self.scenario == 2 && self.dim == 2 {
                    self.nc = 2;
                }
                self.sync_engine();
            }
            return false;
        };
        self.sw_install_buffers(psi, tmp);
        true
    }

    pub(crate) fn sw_clear(&mut self) {
        for v in self.sw.psi.iter_mut() {
            *v = 0.0;
        }
        self.sw.parts.clear();
        self.sw.part_centers.clear();
        self.sw.part_flux.clear();
        self.sw.flux = [0.0; 3];
    }

    /// Copia ψ (f64) en `buffer_read` (f32) para el render y los análisis genéricos.
    pub(crate) fn sw_mirror(&mut self) {
        let len = self.sw.psi.len().min(self.buffer_read.len());
        for k in 0..len {
            self.buffer_read[k] = self.sw.psi[k] as f32;
        }
    }

    /// Densidad de carga de una celda (f64): |ψ|², o Σ_p |ψ_p|² con partes distinguibles.
    #[inline]
    pub(crate) fn sw_density(&self, i: usize) -> f64 {
        let st = 2 * self.sw_namp();
        if st == 0 {
            return 0.0;
        }
        let b = i * st;
        let e = b + st;
        if self.sw.distinct && !self.sw.parts.is_empty() {
            return self
                .sw
                .parts
                .iter()
                .filter(|p| e <= p.len())
                .map(|p| p[b..e].iter().map(|v| v * v).sum::<f64>())
                .sum();
        }
        if e > self.sw.psi.len() {
            return 0.0;
        }
        self.sw.psi[b..e].iter().map(|v| v * v).sum()
    }

    /// ρ^c(r) = Σ_p Σ_k ψ_pk†·T^c·ψ_pk con partes distinguibles.
    pub(crate) fn sw_colour_density_parts(&self, i: usize, out: &mut [f64]) {
        let ng = self.ym.ng;
        let nco = self.ncol;
        let st = 2 * self.sw.ns * nco;
        for v in out.iter_mut().take(ng) {
            *v = 0.0;
        }
        let mut tmp = [0.0f64; 8];
        for p in &self.sw.parts {
            for k in 0..self.sw.ns {
                let o = i * st + 2 * k * nco;
                let mut v = [cx(0.0, 0.0); 3];
                for a in 0..nco {
                    v[a] = cx(p[o + 2 * a], p[o + 2 * a + 1]);
                }
                self.ym.alg.charge(&v, &mut tmp);
                for c in 0..ng {
                    out[c] += tmp[c];
                }
            }
        }
    }

    /// Vector de color de la componente de espín k en la celda i.
    #[inline]
    pub(crate) fn sw_colour_vec(&self, i: usize, k: usize) -> [C; 3] {
        let nco = self.ncol;
        let b = i * 2 * self.sw.ns * nco + 2 * k * nco;
        let mut v = [cx(0.0, 0.0); 3];
        for (a, va) in v.iter_mut().enumerate().take(nco) {
            *va = cx(self.sw.psi[b + 2 * a], self.sw.psi[b + 2 * a + 1]);
        }
        v
    }

    pub(crate) fn sw_refresh_phases(&mut self) -> bool {
        let links = self.dim * self.n;
        if self.em.a.len() < links && !self.ensure_em_static_buffers() {
            return false;
        }
        if self.em.a.len() < links {
            return false;
        }
        let q = self.em.q;
        if self.sw.ph.len() != 2 * links {
            let Some(v) = crate::util::try_alloc_vec(2 * links, 0.0f64) else {
                self.set_message("Memoria insuficiente para las fases gauge del espinor.");
                return false;
            };
            self.sw.ph = v;
        }
        for l in 0..links {
            let (s, c) = (q * self.em.a[l]).sin_cos();
            self.sw.ph[2 * l] = c;
            self.sw.ph[2 * l + 1] = s;
        }
        self.sw.ph_valid = true;
        self.sw.ph_gen = self.em.phase_gen;
        true
    }

    /// Un paso del escenario Dirac 3D o Weyl.
    pub(crate) fn spinor_step(&mut self) {
        let ns = self.sw.ns;
        let nc = self.ncol;
        let st_ = 2 * ns * nc;
        let parity = if self.sw.alternating() { (self.t & 1) as usize } else { 0 };
        let gauge = self.em.mode != 0;
        let mut dynamic = self.em.mode == 2;
        if gauge && nc == 1 {
            if (!self.sw.ph_valid || self.sw.ph_gen != self.em.phase_gen || self.sw.ph.len() != 2 * self.dim * self.n)
                && !self.sw_refresh_phases()
            {
                return;
            }
            if dynamic && self.em.j.len() < self.dim * self.n && !self.ensure_em_full_buffers() {
                dynamic = false;
            }
        }
        let mut psi = std::mem::take(&mut self.sw.psi);
        let mut tmp = std::mem::take(&mut self.sw.tmp);
        let mut parts = std::mem::take(&mut self.sw.parts);
        let mut jbuf = if dynamic {
            if nc == 1 {
                std::mem::take(&mut self.em.j)
            } else {
                std::mem::take(&mut self.ym.j)
            }
        } else {
            Vec::new()
        };
        jbuf.fill(0.0);
        let track = self.sw.track_flux;
        let mut flux = [0.0f64; 3];
        let mut pflux = std::mem::take(&mut self.sw.part_flux);
        if track {
            pflux.resize(parts.len(), [0.0; 3]);
            pflux.fill([0.0; 3]);
        } else {
            pflux.clear();
        }
        let nsub = self.sw.seq[parity].len();
        let distinct = self.sw.distinct && !parts.is_empty();
        for s in 0..nsub {
            let sub = self.sw.seq[parity][s];
            let m = self.sw.mat_in[parity][s];
            let cur = dynamic && !(self.sw.slice && sub.axis == 2);
            self.sw_apply_matrix(&mut psi, &m, ns, nc);
            if track {
                flux[sub.axis] += self.sw_sub_flux(&psi, &sub, ns, nc);
            }
            self.sw_shift_dispatch(&psi, &mut tmp, &sub, gauge, if cur && !distinct { Some(&mut jbuf) } else { None }, ns, nc);
            std::mem::swap(&mut psi, &mut tmp);
            if self.has_walls {
                self.sw_absorb_walls(&mut psi, st_);
            }
            for (ip, p) in parts.iter_mut().enumerate() {
                self.sw_apply_matrix(p, &m, ns, nc);
                if track {
                    pflux[ip][sub.axis] += self.sw_sub_flux(p, &sub, ns, nc);
                }
                self.sw_shift_dispatch(p, &mut tmp, &sub, gauge, if cur && distinct { Some(&mut jbuf) } else { None }, ns, nc);
                std::mem::swap(p, &mut tmp);
                if self.has_walls {
                    self.sw_absorb_walls(p, st_);
                }
            }
        }
        self.sw_finish(&mut psi, parity, ns, nc);
        for p in parts.iter_mut() {
            self.sw_finish(p, parity, ns, nc);
        }
        if dynamic {
            if nc == 1 {
                self.em.j = jbuf;
            } else {
                self.ym.j = jbuf;
            }
        }
        self.sw.psi = psi;
        self.sw.tmp = tmp;
        self.sw.parts = parts;
        if track {
            self.sw.flux = flux;
            self.sw.part_flux = pflux;
        }
        self.t = self.t.wrapping_add(1);
        if !self.sw.defer_mirror {
            self.sw_mirror();
        }
    }

    /// Paso inverso (F⁻¹ = F†) sobre un búfer, sin campo dinámico, masa por celda, potencial ni
    /// muros: deshace la vuelta a la base estándar y la masa uniforme, y después cada subpaso en
    /// orden inverso (el desplazamiento inverso es el mismo con los signos cambiados).
    pub(crate) fn sw_step_back_buffer(&self, psi: &mut Vec<f64>, tmp: &mut Vec<f64>, parity: usize) {
        let (ns, nc) = (self.sw.ns, self.ncol);
        let gauge = self.em.mode != 0;
        let vout = self.sw.mat_out[parity];
        let fin = if !self.sw.weyl && self.sw.mass_kind == 0 { m4_mul(&mass_matrix(self.mass as f64), &vout) } else { vout };
        self.sw_apply_matrix(psi, &m4_dag(&fin), ns, nc);
        for s in (0..self.sw.seq[parity].len()).rev() {
            let mut sub = self.sw.seq[parity][s];
            for c in 0..4 {
                sub.sign[c] = -sub.sign[c];
            }
            self.sw_shift_dispatch(psi, tmp, &sub, gauge, None, ns, nc);
            std::mem::swap(psi, tmp);
            self.sw_apply_matrix(psi, &m4_dag(&self.sw.mat_in[parity][s]), ns, nc);
        }
    }

    /// Un paso hacia delante sobre un búfer aparte (sin corrientes ni campo dinámico).
    pub(crate) fn sw_step_buffer(&self, psi: &mut Vec<f64>, tmp: &mut Vec<f64>, parity: usize) {
        let (ns, nc) = (self.sw.ns, self.ncol);
        let st_ = 2 * ns * nc;
        let gauge = self.em.mode != 0;
        for s in 0..self.sw.seq[parity].len() {
            let sub = self.sw.seq[parity][s];
            self.sw_apply_matrix(psi, &self.sw.mat_in[parity][s], ns, nc);
            self.sw_shift_dispatch(psi, tmp, &sub, gauge, None, ns, nc);
            std::mem::swap(psi, tmp);
            if self.has_walls {
                self.sw_absorb_walls(psi, st_);
            }
        }
        self.sw_finish(psi, parity, ns, nc);
    }

    fn sw_absorb_walls(&self, psi: &mut [f64], st_: usize) {
        for i in 0..self.n {
            if self.wall[i] != 0 {
                psi[i * st_..(i + 1) * st_].fill(0.0);
            }
        }
    }

    fn sw_apply_matrix(&self, psi: &mut [f64], m: &M4, ns: usize, nc: usize) {
        let st_ = 2 * ns * nc;
        for i in 0..self.n {
            let o = i * st_;
            for a in 0..nc {
                let mut v = [cx(0.0, 0.0); 4];
                for (k, vk) in v.iter_mut().enumerate().take(ns) {
                    *vk = cx(psi[o + 2 * (k * nc + a)], psi[o + 2 * (k * nc + a) + 1]);
                }
                for (k, row) in m.iter().enumerate().take(ns) {
                    let mut s = cx(0.0, 0.0);
                    for j in 0..ns {
                        s += row[j] * v[j];
                    }
                    psi[o + 2 * (k * nc + a)] = s.re;
                    psi[o + 2 * (k * nc + a) + 1] = s.im;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sw_shift_dispatch(
        &self,
        src: &[f64],
        dst: &mut [f64],
        sub: &Sub,
        gauge: bool,
        j_out: Option<&mut [f64]>,
        ns: usize,
        nc: usize,
    ) {
        match nc {
            1 => self.sw_shift::<1>(src, dst, sub, gauge, j_out, ns),
            2 => self.sw_shift::<2>(src, dst, sub, gauge, j_out, ns),
            _ => self.sw_shift::<3>(src, dst, sub, gauge, j_out, ns),
        }
    }

    /// Σ_r (Σ₊|p|² − Σ₋|p|²): la norma que el subpaso mueve en +a menos la que mueve en −a.
    fn sw_sub_flux(&self, psi: &[f64], sub: &Sub, ns: usize, nc: usize) -> f64 {
        let st_ = 2 * ns * nc;
        let mut f = 0.0;
        for i in 0..self.n {
            for k in 0..ns {
                let sg = sub.sign[k] as f64;
                if sg == 0.0 {
                    continue;
                }
                let o = i * st_ + 2 * k * nc;
                let mut e = 0.0;
                for c in 0..2 * nc {
                    e += psi[o + c] * psi[o + c];
                }
                f += sg * e;
            }
        }
        f
    }

    /// Desplazamiento *gather* del subpaso con enlaces gauge, fusionado con el cálculo de corrientes
    /// `j_out` (evita evaluar `U_a(r)†·p₋(r+â)` dos veces y usa cuaterniones SU(2) de 32 B en `NC == 2`, P2-10).
    fn sw_shift<const NC: usize>(
        &self,
        src: &[f64],
        dst: &mut [f64],
        sub: &Sub,
        gauge: bool,
        mut j_out: Option<&mut [f64]>,
        ns: usize,
    ) {
        let n = self.n;
        let a = sub.axis;
        let st_ = 2 * ns * NC;
        if self.sw.slice && a == 2 {
            // 2D con k_z fijo: e^{−ik_z} para lo que avanza y e^{+ik_z} para lo que retrocede
            let (sn, cs) = self.sw.kz.sin_cos();
            for i in 0..n {
                let o = i * st_;
                for k in 0..ns {
                    let sg = sub.sign[k];
                    for c in 0..NC {
                        let p = o + 2 * (k * NC + c);
                        let (re, im) = (src[p], src[p + 1]);
                        match sg {
                            1 => {
                                dst[p] = re * cs + im * sn;
                                dst[p + 1] = im * cs - re * sn;
                            }
                            -1 => {
                                dst[p] = re * cs - im * sn;
                                dst[p + 1] = im * cs + re * sn;
                            }
                            _ => {
                                dst[p] = re;
                                dst[p + 1] = im;
                            }
                        }
                    }
                }
            }
            return;
        }
        let has_nb = self.em.nbm.len() == self.dim * n && self.em.nbp.len() == self.dim * n;
        let has_walls = self.has_walls;
        let ng = self.ym.ng;
        let mut tbuf = [0.0f64; 8];
        let mut shift_cell = |i: usize, im_: usize, ip: usize, dst: &mut [f64]| {
            let o = i * st_;
            let record_j = j_out.is_some() && !(has_walls && (self.wall[i] != 0 || self.wall[ip] != 0));
            if !gauge {
                for k in 0..ns {
                    let sg = sub.sign[k];
                    let ko = 2 * k * NC;
                    match sg {
                        1 => {
                            let so = im_ * st_ + ko;
                            dst[o + ko..o + ko + 2 * NC].copy_from_slice(&src[so..so + 2 * NC]);
                        }
                        -1 => {
                            let so = ip * st_ + ko;
                            dst[o + ko..o + ko + 2 * NC].copy_from_slice(&src[so..so + 2 * NC]);
                        }
                        _ => {
                            dst[o + ko..o + ko + 2 * NC].copy_from_slice(&src[o + ko..o + ko + 2 * NC]);
                        }
                    }
                }
                return;
            }
            if NC == 1 {
                let l_im = a * n + im_;
                let l_i = a * n + i;
                let (c_im, s_im) = (self.sw.ph[2 * l_im], self.sw.ph[2 * l_im + 1]);
                let (c_i, s_i) = (self.sw.ph[2 * l_i], -self.sw.ph[2 * l_i + 1]);
                let mut js = 0.0;
                for k in 0..ns {
                    let sg = sub.sign[k];
                    let ko = 2 * k;
                    match sg {
                        1 => {
                            let so = im_ * st_ + ko;
                            let (re, imv) = (src[so], src[so + 1]);
                            dst[o + ko] = re * c_im - imv * s_im;
                            dst[o + ko + 1] = re * s_im + imv * c_im;
                            if record_j {
                                let (rh, ih) = (src[o + ko], src[o + ko + 1]);
                                js += rh * rh + ih * ih;
                            }
                        }
                        -1 => {
                            let so = ip * st_ + ko;
                            let (re, imv) = (src[so], src[so + 1]);
                            dst[o + ko] = re * c_i - imv * s_i;
                            dst[o + ko + 1] = re * s_i + imv * c_i;
                            if record_j {
                                js -= re * re + imv * imv;
                            }
                        }
                        _ => {
                            dst[o + ko] = src[o + ko];
                            dst[o + ko + 1] = src[o + ko + 1];
                        }
                    }
                }
                if record_j {
                    if let Some(j) = j_out.as_deref_mut() {
                        j[l_i] += js;
                    }
                }
            } else if NC == 2 {
                // Ruta rápida SU(2): carga cada cuaternión de 32 B una sola vez por celda (fuera de `for k`).
                let q_im = self.ym.link_quat(a * n + im_);
                let q_i = self.ym.link_quat(a * n + i);
                let mut dj = [0.0f64; 3];
                for k in 0..ns {
                    let sg = sub.sign[k];
                    let ko = 4 * k;
                    match sg {
                        1 => {
                            let so = im_ * st_ + ko;
                            let v = quat_apply_doublet(&q_im, [cx(src[so], src[so + 1]), cx(src[so + 2], src[so + 3])]);
                            dst[o + ko] = v[0].re;
                            dst[o + ko + 1] = v[0].im;
                            dst[o + ko + 2] = v[1].re;
                            dst[o + ko + 3] = v[1].im;
                            if record_j {
                                let vh = [cx(src[o + ko], src[o + ko + 1]), cx(src[o + ko + 2], src[o + ko + 3])];
                                let qh = su2_charge_doublet(vh);
                                dj[0] += qh[0];
                                dj[1] += qh[1];
                                dj[2] += qh[2];
                            }
                        }
                        -1 => {
                            let so = ip * st_ + ko;
                            let w = quat_apply_dag_doublet(&q_i, [cx(src[so], src[so + 1]), cx(src[so + 2], src[so + 3])]);
                            dst[o + ko] = w[0].re;
                            dst[o + ko + 1] = w[0].im;
                            dst[o + ko + 2] = w[1].re;
                            dst[o + ko + 3] = w[1].im;
                            if record_j {
                                let qw = su2_charge_doublet(w);
                                dj[0] -= qw[0];
                                dj[1] -= qw[1];
                                dj[2] -= qw[2];
                            }
                        }
                        _ => {
                            dst[o + ko..o + ko + 4].copy_from_slice(&src[o + ko..o + ko + 4]);
                        }
                    }
                }
                if record_j {
                    if let Some(j) = j_out.as_deref_mut() {
                        let jo = (a * n + i) * 3;
                        j[jo] += dj[0];
                        j[jo + 1] += dj[1];
                        j[jo + 2] += dj[2];
                    }
                }
            } else {
                // SU(3): carga cada enlace una sola vez por celda y reutiliza `U†·p₋` para `dst` y `j_out`.
                let u_im = self.ym.link(a * n + im_);
                let u_i = self.ym.link(a * n + i);
                let jo = (a * n + i) * ng;
                for k in 0..ns {
                    let sg = sub.sign[k];
                    let ko = 2 * k * NC;
                    match sg {
                        1 => {
                            let so = im_ * st_ + ko;
                            let v = u_im.apply(&ld::<NC>(src, so));
                            st::<NC>(dst, o + ko, &v);
                            if record_j {
                                let vh = ld::<NC>(src, o + ko);
                                self.ym.alg.charge(&vh, &mut tbuf);
                                if let Some(j) = j_out.as_deref_mut() {
                                    for c in 0..ng {
                                        j[jo + c] += tbuf[c];
                                    }
                                }
                            }
                        }
                        -1 => {
                            let so = ip * st_ + ko;
                            let w = u_i.apply_dag(&ld::<NC>(src, so));
                            st::<NC>(dst, o + ko, &w);
                            if record_j {
                                self.ym.alg.charge(&w, &mut tbuf);
                                if let Some(j) = j_out.as_deref_mut() {
                                    for c in 0..ng {
                                        j[jo + c] -= tbuf[c];
                                    }
                                }
                            }
                        }
                        _ => {
                            dst[o + ko..o + ko + 2 * NC].copy_from_slice(&src[o + ko..o + ko + 2 * NC]);
                        }
                    }
                }
            }
        };
        if has_nb {
            let nbm = &self.em.nbm[a * n..(a + 1) * n];
            let nbp = &self.em.nbp[a * n..(a + 1) * n];
            for i in 0..n {
                shift_cell(i, nbm[i] as usize, nbp[i] as usize, dst);
            }
        } else {
            // Bucle anidado por ejes sin divisiones ni módulos enteros vía `coords(i)`.
            let (w, h) = (self.w, self.h);
            let wh = w * h;
            let d = if self.dim == 3 { self.d } else { 1 };
            match a {
                0 => {
                    for z in 0..d {
                        let zoff = z * wh;
                        for y in 0..h {
                            let row = zoff + y * w;
                            for x in 0..w {
                                let xm = if x == 0 { w - 1 } else { x - 1 };
                                let xp = if x + 1 == w { 0 } else { x + 1 };
                                shift_cell(row + x, row + xm, row + xp, dst);
                            }
                        }
                    }
                }
                1 => {
                    for z in 0..d {
                        let zoff = z * wh;
                        for y in 0..h {
                            let ym = if y == 0 { h - 1 } else { y - 1 };
                            let yp = if y + 1 == h { 0 } else { y + 1 };
                            let row = zoff + y * w;
                            let row_m = zoff + ym * w;
                            let row_p = zoff + yp * w;
                            for x in 0..w {
                                shift_cell(row + x, row_m + x, row_p + x, dst);
                            }
                        }
                    }
                }
                _ => {
                    for z in 0..d {
                        let zm = if z == 0 { d - 1 } else { z - 1 };
                        let zp = if z + 1 == d { 0 } else { z + 1 };
                        let plane = z * wh;
                        let plane_m = zm * wh;
                        let plane_p = zp * wh;
                        for p in 0..wh {
                            shift_cell(plane + p, plane_m + p, plane_p + p, dst);
                        }
                    }
                }
            }
        }
    }

    /// Vuelta a la base estándar, masa (uniforme o por celda), potencial y muros.
    fn sw_finish(&self, psi: &mut [f64], parity: usize, ns: usize, nc: usize) {
        let vout = self.sw.mat_out[parity];
        let uniform_mass = !self.sw.weyl && self.sw.mass_kind == 0;
        let fin = if uniform_mass { m4_mul(&mass_matrix(self.mass as f64), &vout) } else { vout };
        self.sw_apply_matrix(psi, &fin, ns, nc);
        let st_ = 2 * ns * nc;
        if ns == 4 && self.sw.mass_kind == 1 {
            // M = cos μ − i·sin μ·(cos θ·β + sin θ·B₂): [[c − ia, −b], [b, c + ia]] en el índice τ
            for i in 0..self.n {
                let (c, a, b) = (self.sw.mass_cell[3 * i], self.sw.mass_cell[3 * i + 1], self.sw.mass_cell[3 * i + 2]);
                let o = i * st_;
                for sgm in 0..2 {
                    for col in 0..nc {
                        let p0 = o + 2 * (sgm * nc + col);
                        let p1 = o + 2 * ((2 + sgm) * nc + col);
                        let u = cx(psi[p0], psi[p0 + 1]);
                        let l = cx(psi[p1], psi[p1 + 1]);
                        let nu = cx(c, -a) * u - l * b;
                        let nl = u * b + cx(c, a) * l;
                        psi[p0] = nu.re;
                        psi[p0 + 1] = nu.im;
                        psi[p1] = nl.re;
                        psi[p1 + 1] = nl.im;
                    }
                }
            }
        } else if ns == 4 && nc == 2 && self.sw.mass_kind == 2 {
            // M = cos μ − i·sin μ·β⊗(n·τ), con (c, s·n) por celda
            for i in 0..self.n {
                let c = self.sw.mass_cell[4 * i];
                let (nx, ny, nz) = (self.sw.mass_cell[4 * i + 1], self.sw.mass_cell[4 * i + 2], self.sw.mass_cell[4 * i + 3]);
                let o = i * st_;
                for k in 0..4 {
                    let b = if k < 2 { 1.0 } else { -1.0 };
                    let p = o + 2 * k * nc;
                    let v0 = cx(psi[p], psi[p + 1]);
                    let v1 = cx(psi[p + 2], psi[p + 3]);
                    // (n·τ)·v
                    let t0 = v0 * nz + v1 * cx(nx, -ny);
                    let t1 = v0 * cx(nx, ny) - v1 * nz;
                    let f = cx(0.0, -b);
                    let r0 = v0 * c + f * t0;
                    let r1 = v1 * c + f * t1;
                    psi[p] = r0.re;
                    psi[p + 1] = r0.im;
                    psi[p + 2] = r1.re;
                    psi[p + 3] = r1.im;
                }
            }
        }
        if self.has_potential {
            for i in 0..self.n {
                let v = self.potential[i] as f64;
                if v == 0.0 {
                    continue;
                }
                let (s, c) = (-v).sin_cos();
                let o = i * st_;
                for k in 0..ns * nc {
                    let (re, im) = (psi[o + 2 * k], psi[o + 2 * k + 1]);
                    psi[o + 2 * k] = re * c - im * s;
                    psi[o + 2 * k + 1] = re * s + im * c;
                }
            }
        }
        if self.has_walls {
            self.sw_absorb_walls(psi, st_);
        }
    }
}
