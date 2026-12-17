//! Operador de evolución en Fourier, proyectores de banda, preparación de paquetes y diagnósticos.

use super::{
    band_projector_eig, band_projector_s, m4_apply, m4_dag, m4_identity, m4_mul, mass_matrix, M4,
};
use crate::fftn::{wavenumber, FftN};
use crate::linalg::{eig, orthonormalize_columns};
use crate::sun::C;
use crate::util::{cx, min_image, wrap_angle};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;

impl QuantumSpacetimeUniverse {
    // ---------------------------------------------------------------- operador en Fourier

    /// Operador de un paso en Fourier (sin campo y con la masa uniforme), de la paridad dada.
    pub(crate) fn sw_step_matrix(&self, parity: usize, k: [f64; 3]) -> M4 {
        let ns = self.sw.ns;
        let mut u = m4_identity();
        for (s, sub) in self.sw.seq[parity].iter().enumerate() {
            u = m4_mul(&self.sw.mat_in[parity][s], &u);
            let kk = k[sub.axis];
            let mut d = m4_identity();
            for (c, row) in d.iter_mut().enumerate().take(ns) {
                row[c] = match sub.sign[c] {
                    1 => C::from_polar(1.0, -kk),
                    -1 => C::from_polar(1.0, kk),
                    _ => cx(1.0, 0.0),
                };
            }
            u = m4_mul(&d, &u);
        }
        let vout = self.sw.mat_out[parity];
        let fin = if !self.sw.weyl && self.sw.mass_kind == 0 { m4_mul(&mass_matrix(self.mass as f64), &vout) } else { vout };
        m4_mul(&fin, &u)
    }

    /// Operador de un período (1 o 2 pasos) que empieza en el paso de paridad `start`.
    pub(crate) fn sw_period_matrix(&self, start: usize, k: [f64; 3]) -> M4 {
        if self.sw.alternating() {
            let a = self.sw_step_matrix(start & 1, k);
            let b = self.sw_step_matrix((start + 1) & 1, k);
            m4_mul(&b, &a)
        } else {
            self.sw_step_matrix(0, k)
        }
    }

    /// Proyector de banda del operador de un período en k.
    pub(crate) fn sw_projector(&self, start: usize, k: [f64; 3], band: i32) -> M4 {
        let w = self.sw_period_matrix(start, k);
        let ns = self.sw.ns;
        match band_projector_s(&w, ns, band) {
            Some(p) => p,
            None => {
                // s ≈ 0 (nodo) o S² no proporcional a 1 (orden fijo): diagonalizar
                let wd = m4_dag(&w);
                let mut tr = 0.0;
                for i in 0..ns {
                    for j in 0..ns {
                        tr += ((w[i][j] - wd[i][j]) / cx(0.0, 2.0)).norm_sqr();
                    }
                }
                if tr < 1e-18 {
                    // Nodo degenerado (W ≈ ±I): equipartición ½·I para preservar P_+ + P_- = I
                    let mut half_id = [[cx(0.0, 0.0); 4]; 4];
                    for (i, row) in half_id.iter_mut().enumerate().take(ns) {
                        row[i] = cx(0.5, 0.0);
                    }
                    return half_id;
                }
                band_projector_eig(&w, ns, band)
            }
        }
    }

    /// Cuasi-energía de la banda +1 por paso en k (en orden fijo de Dirac, media de los niveles
    /// positivos desdoblados; en orden alternado o Weyl, los niveles de espín son degenerados).
    pub(crate) fn sw_omega(&self, k: [f64; 3]) -> f64 {
        if !self.sw.weyl && self.sw.fixed_order {
            let lv = self.sw_band_levels(k);
            if !lv.is_empty() {
                return lv.iter().sum::<f64>() / lv.len() as f64;
            }
            return 0.0;
        }
        let n = self.sw.ns;
        let ns = n as f64;
        let w = self.sw_period_matrix(0, k);
        let tr: C = (0..n).map(|i| w[i][i]).sum();
        let cw = tr.re / ns;
        // Para evolución unitaria degenerada W = cos(pω)I − i·sin(pω)Ĥ (Ĥ² = I),
        // (W − W†)/(2i) = −sin(pω)Ĥ ⇒ |sin(pω)| = √(‖W − W†‖_F² / (4 n_s)), sin cancelación en ω → 0, π.
        let mut ah2 = 0.0f64;
        for (i, row) in w.iter().enumerate().take(n) {
            for (j, &wij) in row.iter().enumerate().take(n) {
                let d = wij - w[j][i].conj();
                ah2 += d.norm_sqr();
            }
        }
        let sw = (0.25 * ah2 / ns).sqrt();
        let p = self.sw.period() as f64;
        sw.atan2(cw) / p
    }

    /// Las cuasi-energías por paso de los estados de la banda +1 en k (orden fijo: dos niveles
    /// de espín distintos), por diagonalización.
    pub(crate) fn sw_band_levels(&self, k: [f64; 3]) -> Vec<f64> {
        let ns = self.sw.ns;
        let w = self.sw_period_matrix(0, k);
        let mut a = vec![cx(0.0, 0.0); ns * ns];
        for i in 0..ns {
            for j in 0..ns {
                a[i * ns + j] = w[i][j];
            }
        }
        let p = self.sw.period() as f64;
        let mut v: Vec<f64> = eig(a, ns).values.iter().map(|l| -l.arg() / p).filter(|o| *o > 0.0).collect();
        v.sort_by(f64::total_cmp);
        v
    }

    /// Espinor de la banda en k₀ con el espín pedido (Dirac: P·(ξ, 0) o P·(0, ξ); Weyl: P·ξ).
    pub(crate) fn sw_band_spinor(&self, k0: [f64; 3], band: i32) -> [C; 4] {
        let sd = self.sw.spin_dir;
        let nrm = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2]).sqrt().max(1e-12);
        let th = (sd[2] / nrm).clamp(-1.0, 1.0).acos();
        let ph = sd[1].atan2(sd[0]);
        let xi = [cx((0.5 * th).cos(), 0.0), C::from_polar((0.5 * th).sin(), ph)];
        let mut v = [cx(0.0, 0.0); 4];
        if self.sw.ns == 4 {
            let off = if band >= 0 { 0 } else { 2 };
            v[off] = xi[0];
            v[off + 1] = xi[1];
        } else {
            v[0] = xi[0];
            v[1] = xi[1];
        }
        let p = self.sw_projector((self.t & 1) as usize, k0, band);
        let mut u = m4_apply(&p, &v);
        let mut nn: f64 = u.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        if nn < 1e-6 {
            // El espín pedido no tiene componente en la banda: probar vectores de la base ortogonal
            for cand in 0..self.sw.ns {
                let mut alt = [cx(0.0, 0.0); 4];
                alt[cand] = cx(1.0, 0.0);
                let trial = m4_apply(&p, &alt);
                let tn: f64 = trial.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
                if tn > nn {
                    u = trial;
                    nn = tn;
                    if nn >= 1e-6 {
                        break;
                    }
                }
            }
        }
        let nn = nn.max(1e-300);
        for c in u.iter_mut() {
            *c /= nn;
        }
        u
    }
}

/// Especificación de un paquete gaussiano de espinor 3D/Weyl para `sw_build_packet`.
#[derive(Clone, Copy)]
pub(crate) struct SpinorPacketSpec {
    pub c0: [f64; 3],
    pub sigma: [f64; 3],
    pub k0: [f64; 3],
    pub band: i32,
    pub colour: [C; 3],
    pub project: bool,
    pub amount: f64,
}

impl QuantumSpacetimeUniverse {
    /// Paquete gaussiano proyectado sobre su banda (§4.3): envolvente con e^{ik₀·r}, espinor de la
    /// banda en k₀ (⊗ color), FFT de cada componente por P(k) y vuelta. Devuelve el paquete (norma
    /// `amount`) en un búfer aparte.
    pub(crate) fn sw_build_packet(&mut self, spec: SpinorPacketSpec) -> Vec<f64> {
        let SpinorPacketSpec { c0, sigma, k0, band, colour, project, amount } = spec;
        let ns = self.sw.ns;
        let nco = self.ncol;
        let namp = ns * nco;
        let n = self.n;
        let est_pkt = n
            .checked_mul(namp)
            .and_then(|v| v.checked_mul(2 * std::mem::size_of::<C>()));
        if !self.check_mode_budget(est_pkt, "el paquete de espinores") {
            return Vec::new();
        }
        let spinor = self.sw_band_spinor(k0, band);
        let cn: f64 = colour.iter().take(nco).map(|v| v.norm_sqr()).sum::<f64>().sqrt().max(1e-300);
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let mut comps: Vec<Vec<C>> = Vec::with_capacity(namp);
        for _ in 0..namp {
            let Some(buf) = crate::util::try_alloc_vec(n, cx(0.0, 0.0)) else {
                self.set_message("Memoria insuficiente para construir el paquete de espinores.");
                return Vec::new();
            };
            comps.push(buf);
        }
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let (x, y, z) = self.coords(i);
            let p = [x as f64, y as f64, z as f64];
            let mut arg = 0.0;
            let mut ph = 0.0;
            for a in 0..self.dim {
                let dx = min_image(p[a] - c0[a], dims[a]);
                arg += dx * dx / (2.0 * sigma[a] * sigma[a]);
                ph += k0[a] * dx;
            }
            if arg > 40.0 {
                continue;
            }
            let e = C::from_polar((-arg).exp(), ph);
            for k in 0..ns {
                for a in 0..nco {
                    comps[k * nco + a][i] = e * spinor[k] * colour[a] / cn;
                }
            }
        }
        if project {
            let Some(mut fft) = self.take_fft() else {
                return Vec::new();
            };
            for c in comps.iter_mut() {
                fft.forward(c);
            }
            let start = (self.t & 1) as usize;
            #[allow(clippy::needless_range_loop)]
            for i in 0..n {
                let (x, y, z) = self.coords(i);
                let kz = if self.dim == 3 { wavenumber(z, self.d) } else { self.sw.kz };
                let k = [wavenumber(x, self.w), wavenumber(y, self.h), kz];
                let w = self.sw_period_matrix(start, k);
                let p = match band_projector_s(&w, ns, band) {
                    Some(p) => p,
                    None => {
                        let wd = m4_dag(&w);
                        let mut tr = 0.0;
                        for a in 0..ns {
                            for b in 0..ns {
                                tr += ((w[a][b] - wd[a][b]) / cx(0.0, 2.0)).norm_sqr();
                            }
                        }
                        if tr < 1e-18 {
                            // Nodo degenerado (W ≈ ±I): `sw_projector` aplica equipartición ½·I
                            // (50% en cada banda), así que ningún vector no nulo es puro de una banda;
                            // anular este modo garantiza pureza de banda en paquetes proyectados.
                            for a in 0..nco {
                                for kk in 0..ns {
                                    comps[kk * nco + a][i] = cx(0.0, 0.0);
                                }
                            }
                            continue;
                        }
                        band_projector_eig(&w, ns, band)
                    }
                };
                for a in 0..nco {
                    let mut v = [cx(0.0, 0.0); 4];
                    for kk in 0..ns {
                        v[kk] = comps[kk * nco + a][i];
                    }
                    let r = m4_apply(&p, &v);
                    for kk in 0..ns {
                        comps[kk * nco + a][i] = r[kk];
                    }
                }
            }
            for c in comps.iter_mut() {
                fft.inverse(c);
            }
            self.fft = Some(fft);
        }
        let norm: f64 = comps.iter().map(|c| c.iter().map(|v| v.norm_sqr()).sum::<f64>()).sum();
        let s = if norm > 0.0 { (amount / norm).sqrt() } else { 0.0 };
        // Con un campo U(1), el paquete se construye en el gauge donde A ≈ 0 junto a r₀ y se lleva
        // al gauge del campo con e^{iq·A(r₀)·(r − r₀)}: así su momento cinético es k₀ (§2.10).
        let qa = self.sw_packet_gauge_phase(c0);
        let Some(out_len) = n.checked_mul(2).and_then(|v| v.checked_mul(namp)) else {
            return Vec::new();
        };
        let Some(mut out) = crate::util::try_alloc_vec(out_len, 0.0f64) else {
            self.set_message("Memoria insuficiente para construir el paquete de espinores.");
            return Vec::new();
        };
        for i in 0..n {
            let ph = if qa != [0.0; 3] {
                let (x, y, z) = self.coords(i);
                let p = [x as f64, y as f64, z as f64];
                let mut a = 0.0;
                for ax in 0..self.dim {
                    a += qa[ax] * min_image(p[ax] - c0[ax], dims[ax]);
                }
                C::from_polar(s, a)
            } else {
                cx(s, 0.0)
            };
            for k in 0..namp {
                let v = comps[k][i] * ph;
                out[i * 2 * namp + 2 * k] = v.re;
                out[i * 2 * namp + 2 * k + 1] = v.im;
            }
        }
        out
    }

    /// q·A(r₀) promediado en los dos enlaces de cada eje que tocan la celda de r₀ (U(1)).
    fn sw_packet_gauge_phase(&self, c0: [f64; 3]) -> [f64; 3] {
        if self.em.mode == 0 || self.ncol > 1 || !self.sw.gauge_compensation || self.em.a.len() < self.dim * self.n {
            return [0.0; 3];
        }
        let wrap_coord = |v: f64, l: usize| -> i32 {
            if l == 0 || !v.is_finite() { 0 } else { v.rem_euclid(l as f64).round() as i32 }
        };
        let c = self.wrap_cell(wrap_coord(c0[0], self.w), wrap_coord(c0[1], self.h), wrap_coord(c0[2], self.d));
        let n = self.n;
        let q = self.em.q;
        let mut r = [0.0; 3];
        for (a, ra) in r.iter_mut().enumerate().take(self.dim) {
            *ra = q * 0.5 * (self.em.a[a * n + c] + self.em.a[a * n + self.nb(c, a, -1)]);
        }
        r
    }

    /// Potencial φ de −∇²_red φ = src (media nula) en el toro, por FFT (reutilizando `fft`).
    pub(crate) fn poisson_potential(&self, src: &[f64], fft: &mut FftN) -> Vec<f64> {
        let Some(mut buf) = crate::util::try_alloc_vec(self.n, cx(0.0, 0.0)) else {
            return Vec::new();
        };
        for (dst, &v) in buf.iter_mut().zip(src.iter()) {
            *dst = cx(v, 0.0);
        }
        self.poisson_solve_torus_inplace(&mut buf, fft);
        let Some(mut out) = crate::util::try_alloc_vec(self.n, 0.0f64) else {
            return Vec::new();
        };
        for (dst, c) in out.iter_mut().zip(buf.iter()) {
            *dst = c.re;
        }
        out
    }

    /// ⟨E_a⟩ del potencial φ (E en los enlaces, −(φ(r + â) − φ(r)), promediado en las dos caras de
    /// cada celda) sobre la densidad `rho`.
    pub(crate) fn field_mean_over(&self, phi: &[f64], rho: &[f64], axis: usize) -> f64 {
        let tot: f64 = rho.iter().sum();
        let mut acc = 0.0;
        for i in 0..self.n {
            if rho[i] == 0.0 {
                continue;
            }
            let (ip, im) = (self.nb(i, axis, 1), self.nb(i, axis, -1));
            let e_here = -(phi[ip] - phi[i]);
            let e_back = -(phi[i] - phi[im]);
            acc += rho[i] * 0.5 * (e_here + e_back);
        }
        acc / tot.max(1e-300)
    }

    pub(crate) fn buffer_density(&self, b: &[f64]) -> Vec<f64> {
        let st = 2 * self.sw_namp();
        if st == 0 || b.len() < self.n.saturating_mul(st) {
            return Vec::new();
        }
        let Some(mut out) = crate::util::try_alloc_vec(self.n, 0.0f64) else {
            return Vec::new();
        };
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = b[i * st..(i + 1) * st].iter().map(|v| v * v).sum();
        }
        out
    }

    /// Suma un búfer al estado (y, en el modo por partes, lo guarda como parte propia, hasta 16 partes).
    pub(crate) fn sw_add_buffer(&mut self, b: Vec<f64>, center: [f64; 3]) {
        const MAX_SW_PARTS: usize = 16;
        if !self.sw.active || self.sw.psi.is_empty() || b.len() != self.sw.psi.len() {
            return;
        }
        if self.sw.parts_mode && self.sw.parts.len() >= MAX_SW_PARTS {
            self.set_message("Límite de 16 partes simultáneas en modo espinores alcanzado.");
            return;
        }
        for (p, v) in self.sw.psi.iter_mut().zip(b.iter()) {
            *p += *v;
        }
        if self.sw.parts_mode {
            self.sw.parts.push(b);
            self.sw.part_centers.push(center);
        }
        self.sw.center = center;
        self.sw_mirror();
    }

    /// Centroide lineal (relativo a `center`, con imagen mínima) de un búfer.
    pub(crate) fn sw_buffer_centroid(&self, b: &[f64], center: [f64; 3]) -> [f64; 4] {
        let st_ = 2 * self.sw_namp();
        if st_ == 0 || b.len() < self.n.saturating_mul(st_) {
            return [0.0; 4];
        }
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let mut acc = [0.0f64; 3];
        let mut tot = 0.0;
        for i in 0..self.n {
            let e: f64 = b[i * st_..(i + 1) * st_].iter().map(|v| v * v).sum();
            if e == 0.0 {
                continue;
            }
            let (x, y, z) = self.coords(i);
            let p = [x as f64, y as f64, z as f64];
            for a in 0..3 {
                acc[a] += e * min_image(p[a] - center[a], dims[a]);
            }
            tot += e;
        }
        if tot <= 0.0 {
            return [center[0], center[1], center[2], 0.0];
        }
        [center[0] + acc[0] / tot, center[1] + acc[1] / tot, center[2] + acc[2] / tot, tot]
    }

    /// ⟨Σ_a⟩ (Dirac, Σ = 1⊗σ) o ⟨σ_a⟩ (Weyl) de un búfer, sin normalizar, y su norma.
    pub(crate) fn sw_buffer_spin(&self, b: &[f64]) -> [f64; 4] {
        let ns = self.sw.ns;
        let nco = self.ncol;
        let st_ = 2 * ns * nco;
        let mut s = [0.0f64; 4];
        for i in 0..self.n {
            let o = i * st_;
            for blk in 0..ns / 2 {
                for a in 0..nco {
                    let u = cx(b[o + 2 * ((2 * blk) * nco + a)], b[o + 2 * ((2 * blk) * nco + a) + 1]);
                    let d = cx(b[o + 2 * ((2 * blk + 1) * nco + a)], b[o + 2 * ((2 * blk + 1) * nco + a) + 1]);
                    let ud = u.conj() * d;
                    s[0] += 2.0 * ud.re;
                    s[1] += 2.0 * ud.im;
                    s[2] += u.norm_sqr() - d.norm_sqr();
                    s[3] += u.norm_sqr() + d.norm_sqr();
                }
            }
        }
        s
    }

    /// Fracción de la norma en la banda +1 (proyector de la FFT, supone A = 0 o pequeño).
    pub(crate) fn sw_band_fraction(&self, b: &[f64], fft: &mut FftN) -> f64 {
        let ns = self.sw.ns;
        let nco = self.ncol;
        let namp = ns * nco;
        let n = self.n;
        let mut comps: Vec<Vec<C>> = Vec::with_capacity(namp);
        for k in 0..namp {
            let Some(mut c) = crate::util::try_alloc_vec(n, cx(0.0, 0.0)) else {
                return f64::NAN;
            };
            for (i, slot) in c.iter_mut().enumerate() {
                *slot = cx(b[i * 2 * namp + 2 * k], b[i * 2 * namp + 2 * k + 1]);
            }
            fft.forward(&mut c);
            comps.push(c);
        }
        let start = (self.t & 1) as usize;
        let (mut plus, mut tot) = (0.0, 0.0);
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let (x, y, z) = self.coords(i);
            let kz = if self.dim == 3 { wavenumber(z, self.d) } else { self.sw.kz };
            let k = [wavenumber(x, self.w), wavenumber(y, self.h), kz];
            let p = self.sw_projector(start, k, 1);
            for a in 0..nco {
                let mut v = [cx(0.0, 0.0); 4];
                for kk in 0..ns {
                    v[kk] = comps[kk * nco + a][i];
                }
                let r = m4_apply(&p, &v);
                for kk in 0..ns {
                    plus += (v[kk].conj() * r[kk]).re;
                    tot += v[kk].norm_sqr();
                }
            }
        }
        if tot > 0.0 {
            plus / tot
        } else {
            0.0
        }
    }

    /// Curvatura ∂²ω/∂k_a² en `k`, evitando el pliegue de zona ω = π/2 del orden alternado
    /// y promediando las ramas positivas desdobladas en orden fijo mediante seguimiento de subespacio propio.
    pub(super) fn sw_curvature_at(&self, k: [f64; 3], axis: usize, h: f64) -> Option<f64> {
        let mut kp = k;
        kp[axis] += h;
        let mut km = k;
        km[axis] -= h;
        let p = self.sw.period() as f64;
        let om0 = self.sw_omega(k);
        if (self.sw.weyl || !self.sw.fixed_order) && om0 > 0.02 && om0 < PI / p - 0.02 {
            return Some((self.sw_omega(kp) - 2.0 * om0 + self.sw_omega(km)) / (h * h));
        }
        let ns = self.sw.ns;
        let m = ns / 2;
        let flat = |w: &M4| -> Vec<C> {
            let mut a = vec![cx(0.0, 0.0); ns * ns];
            for i in 0..ns {
                for j in 0..ns {
                    a[i * ns + j] = w[i][j];
                }
            }
            a
        };
        let e0 = eig(flat(&self.sw_period_matrix(0, k)), ns);
        let pos_idx: Vec<usize> = (0..ns)
            .filter(|&j| {
                let om = -e0.values[j].arg();
                om > 1e-9 && om.abs() < PI - 1e-9
            })
            .collect();
        if pos_idx.len() != m {
            return None;
        }
        let raw: Vec<Vec<C>> = pos_idx.iter().map(|&j| e0.vectors[j].clone()).collect();
        let basis = orthonormalize_columns(&raw, 1e-12);
        if basis.len() != m {
            return None;
        }
        let lam0: C = pos_idx.iter().fold(cx(1.0, 0.0), |acc, &j| acc * e0.values[j]);
        let match_prod = |k_sh: [f64; 3]| -> C {
            let es = eig(flat(&self.sw_period_matrix(0, k_sh)), ns);
            let mut scores: Vec<(usize, f64)> = (0..ns)
                .map(|j| {
                    let v = &es.vectors[j];
                    let wgt: f64 = basis
                        .iter()
                        .map(|u| u.iter().zip(v).map(|(a, b)| a.conj() * b).sum::<C>().norm_sqr())
                        .sum();
                    (j, wgt)
                })
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            scores.iter().take(m).fold(cx(1.0, 0.0), |acc, &(j, _)| acc * es.values[j])
        };
        let lamp = match_prod(kp);
        let lamm = match_prod(km);
        let dp = wrap_angle(-(lamp * lam0.conj()).arg());
        let dm = wrap_angle(-(lamm * lam0.conj()).arg());
        Some((dp + dm) / (m as f64 * p * h * h))
    }

    /// ⟨∂²ω/∂k_a²⟩ promediado sobre el espectro de un búfer (la inercia de un paquete, §2.16).
    pub(crate) fn sw_mean_curvature(&self, b: &[f64], axis: usize, fft: &mut FftN) -> f64 {
        if !self.sw.active {
            return f64::NAN;
        }
        let ns = self.sw.ns;
        let nco = self.ncol;
        let namp = ns * nco;
        let n = self.n;
        let Some(mut weight) = crate::util::try_alloc_vec(n, 0.0f64) else {
            return f64::NAN;
        };
        let Some(mut c) = crate::util::try_alloc_vec(n, cx(0.0, 0.0)) else {
            return f64::NAN;
        };
        for k in 0..namp {
            for (i, slot) in c.iter_mut().enumerate() {
                *slot = cx(b[i * 2 * namp + 2 * k], b[i * 2 * namp + 2 * k + 1]);
            }
            fft.forward(&mut c);
            for (wi, ci) in weight.iter_mut().zip(&c) {
                *wi += ci.norm_sqr();
            }
        }
        let tot: f64 = weight.iter().sum();
        if tot <= 0.0 {
            return 0.0;
        }
        let h = 1e-3;
        let mut acc = 0.0;
        let mut used = 0.0;
        for (i, &wi) in weight.iter().enumerate() {
            if wi < 1e-14 * tot {
                continue;
            }
            let (x, y, z) = self.coords(i);
            let kz = if self.dim == 3 { wavenumber(z, self.d) } else { self.sw.kz };
            let k = [wavenumber(x, self.w), wavenumber(y, self.h), kz];
            if let Some(c) = self.sw_curvature_at(k, axis, h) {
                acc += wi * c;
                used += wi;
            }
        }
        if used > 0.0 {
            acc / used
        } else {
            0.0
        }
    }

}
