//! Ley de Gauss covariante, redimensionamiento de búferes de color, energía y paquetes SU(N).

use super::YmField;
use crate::sun::{quat_load, quat_mul, C};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;

impl QuantumSpacetimeUniverse {
    /// Divergencia covariante Σ_a [Ẽ_a(r) − Ad(U_a(r−â))·Ẽ_a(r−â)] para cualquier campo `YmField`.
    pub(crate) fn ym_field_covdiv_at(&self, ym: &YmField, i: usize, out: &mut [f64]) {
        let n = self.n;
        let ng = ym.ng;
        let mut tmp = [0.0f64; 8];
        out[..ng].fill(0.0);
        for a in 0..self.dim {
            let im = self.nb(i, a, -1);
            let e_here = &ym.e[(a * n + i) * ng..(a * n + i + 1) * ng];
            for (o, &ev) in out[..ng].iter_mut().zip(e_here) {
                *o += ev;
            }
            // Ad(U_a(r−â))·Ẽ_a(r−â)
            let u = ym.link(a * n + im);
            let x = ym.alg.combine(&ym.e[(a * n + im) * ng..(a * n + im + 1) * ng]);
            let ad = u.mul(&x).mul_dag(&u);
            ym.alg.components(&ad, &mut tmp);
            for (o, &tv) in out[..ng].iter_mut().zip(&tmp[..ng]) {
                *o -= tv;
            }
        }
    }

    /// G(r) en `out` (ng componentes).
    pub(crate) fn ym_gauss_at(&self, i: usize, out: &mut [f64]) {
        let ng = self.ym.ng;
        let q2 = self.em.q * self.em.q;
        let mut rho = [0.0f64; 8];
        self.colour_density(i, &mut rho);
        self.ym_field_covdiv_at(&self.ym, i, out);
        for (o, &rv) in out[..ng].iter_mut().zip(&rho[..ng]) {
            *o -= q2 * rv;
        }
    }

    pub(crate) fn ym_store_gauss_ref(&mut self) {
        let ng = self.ym.ng;
        if self.ncol <= 1 || ng == 0 || self.ym.e.len() < self.dim * self.n * ng {
            return;
        }
        let mut g = std::mem::take(&mut self.ym.g_ref);
        if !crate::util::try_resize_vec(&mut g, self.n * ng, 0.0) {
            self.ym.g_ref = g;
            return;
        }
        g.truncate(self.n * ng);
        let mut tmp = [0.0f64; 8];
        for i in 0..self.n {
            self.ym_gauss_at(i, &mut tmp);
            g[i * ng..(i + 1) * ng].copy_from_slice(&tmp[..ng]);
        }
        self.ym.g_ref = g;
    }

    pub(crate) fn ym_gauss_residual(&self) -> f64 {
        let ng = self.ym.ng;
        if self.ym.g_ref.len() < self.n * ng || self.ym.e.len() < self.dim * self.n * ng {
            return 0.0;
        }
        let mut tmp = [0.0f64; 8];
        let mut worst = 0.0f64;
        for i in 0..self.n {
            self.ym_gauss_at(i, &mut tmp);
            for (c, &tc) in tmp.iter().enumerate().take(ng) {
                worst = crate::util::max_propagating_nan(worst, (tc - self.ym.g_ref[i * ng + c]).abs());
            }
        }
        worst
    }

    /// Resuelve −∇²φ^c = src^c (media nula, con U = 1) y suma −∇φ^c a Ẽ.
    pub(crate) fn ym_add_gradient(&mut self, src: &[f64]) {
        let n = self.n;
        let ng = self.ym.ng;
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
        for c in 0..ng {
            for (i, bi) in buf.iter_mut().enumerate().take(n) {
                *bi = Complex::new(src[i * ng + c], 0.0);
            }
            self.poisson_solve_torus_inplace(&mut buf, &mut fft);
            for a in 0..self.dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    self.ym.e[(a * n + i) * ng + c] -= buf[ip].re - buf[i].re;
                }
            }
        }
        self.em.cbuf = buf;
        self.fft = Some(fft);
        self.ym.bump_rev();
    }

    /// U = 1 y Ẽ con la ley de Gauss de la materia y de las cargas externas (§2.11).
    pub(crate) fn ym_init_gauss(&mut self) {
        let n = self.n;
        let ng = self.ym.ng;
        let nn = self.ym.n;
        let m2 = 2 * nn * nn;
        for l in 0..self.dim * n {
            self.ym.u[l * m2..(l + 1) * m2].fill(0.0);
            for i in 0..nn {
                self.ym.u[l * m2 + 2 * (i * nn + i)] = 1.0;
            }
        }
        self.ym.e.fill(0.0);
        let q2 = self.em.q * self.em.q;
        let Some(mut fft) = self.take_fft() else {
            self.ym_store_gauss_ref();
            self.ym.bump_rev();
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
        let has_ext = self.ym.rho_ext.len() >= n * ng;
        // Resolver componente por componente reutilizando `cbuf` reduce 8× el pico de RAM en SU(3),
        // y `colour_density_component` evita recalcular los otros `ng - 1` generadores (P2-10).
        for c in 0..ng {
            for (i, bi) in buf.iter_mut().enumerate().take(n) {
                let rho_c = self.colour_density_component(i, c);
                let rext = if has_ext { self.ym.rho_ext[i * ng + c] } else { 0.0 };
                *bi = Complex::new(q2 * (rho_c + rext), 0.0);
            }
            self.poisson_solve_torus_inplace(&mut buf, &mut fft);
            for a in 0..self.dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    self.ym.e[(a * n + i) * ng + c] -= buf[ip].re - buf[i].re;
                }
            }
        }
        self.em.cbuf = buf;
        self.fft = Some(fft);
        self.ym_store_gauss_ref();
        self.ym.bump_rev();
    }

    /// Estima la huella en bytes de activar `ncol` colores (búferes de materia opcionales + YmField + espinores).
    pub(crate) fn estimate_colour_bytes(&self, ncol: usize) -> Option<usize> {
        self.estimate_colour_bytes_inner(ncol, true)
    }

    pub(crate) fn estimate_colour_bytes_gauge_only(&self, ncol: usize) -> Option<usize> {
        self.estimate_colour_bytes_inner(ncol, false)
    }

    fn estimate_colour_bytes_inner(&self, ncol: usize, alloc_matter: bool) -> Option<usize> {
        let ncol = ncol.max(1);
        let mut total = if alloc_matter {
            let n_bufs = if self.sw.active { 1 } else { 2 };
            let buf_elems = self.n.checked_mul(2)?.checked_mul(self.nc.max(1))?.checked_mul(ncol)?;
            buf_elems.checked_mul(n_bufs * std::mem::size_of::<f32>())?
        } else {
            0
        };
        if ncol > 1 {
            let ng = ncol * ncol - 1;
            let links = self.dim.checked_mul(self.n)?;
            let ym_f64 = links
                .checked_mul(2 * ncol * ncol)?
                .checked_add(links.checked_mul(3 * ng)?)?
                .checked_add(self.n.checked_mul(2 * ng)?)?;
            let ym_f32 = self.n.checked_mul(3)?;
            let nb_u32 = links.checked_mul(2)?;
            total = total
                .checked_add(ym_f64.checked_mul(std::mem::size_of::<f64>())?)?
                .checked_add(ym_f32.checked_mul(std::mem::size_of::<f32>())?)?
                .checked_add(nb_u32.checked_mul(std::mem::size_of::<u32>())?)?;
        }
        if alloc_matter && self.sw.active {
            let sw_elems = self.n.checked_mul(2)?.checked_mul(self.sw.ns)?.checked_mul(ncol)?;
            let sw_ph = self.dim.checked_mul(self.n)?.checked_mul(2 * std::mem::size_of::<f64>())?;
            total = total
                .checked_add(sw_elems.checked_mul(2 * std::mem::size_of::<f64>())?)?
                .checked_add(sw_ph)?;
        }
        Some(total)
    }

    /// Reasigna los búferes de la materia para n_c·N amplitudes por celda.
    /// Devuelve `false` sin mutar el estado si excede `MAX_MODE_BYTES`.
    pub(crate) fn resize_colour(&mut self, ncol: usize) -> bool {
        self.resize_colour_inner(ncol, true)
    }

    /// Reasigna solo el campo gauge SU(`ncol`) (sin reservar `buffer_read`/`buffer_write` ociosos,
    /// para modos autónomos como Higgs doblete/adjunto).
    pub(crate) fn resize_colour_gauge_only(&mut self, ncol: usize) -> bool {
        self.resize_colour_inner(ncol, false)
    }

    fn resize_colour_inner(&mut self, ncol: usize, alloc_matter: bool) -> bool {
        if ncol > 1 && !self.check_mode_budget(self.estimate_colour_bytes_inner(ncol, alloc_matter), &format!("SU({ncol})")) {
            return false;
        }
        if alloc_matter {
            let Some(len) = self
                .n
                .checked_mul(2)
                .and_then(|v| v.checked_mul(self.nc.max(1)))
                .and_then(|v| v.checked_mul(ncol.max(1)))
            else {
                self.set_message("Desbordamiento de tamaño de búfer en resize_colour.");
                return false;
            };
            let need_write = !self.sw.active;
            let new_read = if self.buffer_read.len() == len {
                None
            } else {
                let Some(v) = crate::util::try_alloc_vec(len, 0.0f32) else {
                    self.set_message("Memoria insuficiente para los búferes de materia en resize_colour.");
                    return false;
                };
                Some(v)
            };
            let new_write = if !need_write || self.buffer_write.len() == len {
                None
            } else {
                let Some(v) = crate::util::try_alloc_vec(len, 0.0f32) else {
                    self.set_message("Memoria insuficiente para los búferes de materia en resize_colour.");
                    return false;
                };
                Some(v)
            };
            // Reservar los búferes de espinores ANTES de mutar `ncol`/`ym` para evitar fugas OOM en 3D (P1-4).
            let sw_bufs = if self.sw.active {
                let Some(pair) = self.sw_try_alloc_for(ncol) else {
                    return false;
                };
                Some(pair)
            } else {
                None
            };
            let new_ym = if ncol > 1 {
                let Some(ym) = YmField::try_new(ncol, self.dim, self.n) else {
                    self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                    return false;
                };
                ym
            } else {
                YmField::new_minimal(1, self.dim, 0)
            };
            self.ncol = ncol;
            if let Some(v) = new_read {
                self.buffer_read = v;
            } else {
                self.buffer_read.fill(0.0);
            }
            if !need_write {
                self.buffer_write = Vec::new();
            } else if let Some(v) = new_write {
                self.buffer_write = v;
            } else {
                self.buffer_write.fill(0.0);
            }
            if ncol > 1 {
                self.ensure_nb_tables();
            }
            self.ym = new_ym;
            self.em.mode = 0;
            if let Some((sw_psi, sw_tmp)) = sw_bufs {
                self.sw_install_buffers(sw_psi, sw_tmp);
            }
            return true;
        } else {
            let new_ym = if ncol > 1 {
                let Some(ym) = YmField::try_new(ncol, self.dim, self.n) else {
                    self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                    return false;
                };
                ym
            } else {
                YmField::new_minimal(1, self.dim, 0)
            };
            self.ncol = ncol;
            self.buffer_read = Vec::new();
            self.buffer_write = Vec::new();
            self.e_eff = Vec::new();
            if ncol > 1 {
                self.ensure_nb_tables();
            }
            self.ym = new_ym;
        }
        self.em.mode = 0;
        true
    }

    /// Paquete con vector de color: φ·e_colour en todos los canales (Grover) o el espinor de la
    /// banda ⊗ color (Dirac).
    pub(crate) fn add_colour_packet(&mut self, c0: [f64; 3], sigma: f64, amount: f64, k: [f64; 3], colour: [C; 3]) {
        let [cx, cy, cz_] = c0;
        if !(cx.is_finite()
            && cy.is_finite()
            && cz_.is_finite()
            && sigma.is_finite()
            && amount.is_finite()
            && k.iter().all(|v| v.is_finite())
            && colour.iter().all(|c| c.re.is_finite() && c.im.is_finite()))
            || sigma <= 0.0
            || amount <= 0.0
            || !matches!(self.engine, crate::ActiveEngine::Grover | crate::ActiveEngine::Dirac2d)
            || !self.has_matter_read()
        {
            return;
        }
        let mut sum = 0.0f64;
        self.for_gaussian_cells(cx, cy, cz_, sigma, |_, _, e| sum += e * e);
        if sum <= 0.0 {
            return;
        }
        let amp = (amount / sum).sqrt();
        let nc = self.nc;
        let nco = self.ncol;
        let stride = 2 * nc * nco;
        let inv = 1.0 / (nc as f64).sqrt();
        let cn: f64 = colour.iter().take(nco).map(|v| v.norm_sqr()).sum::<f64>().sqrt().max(1e-300);
        let mut buf = std::mem::take(&mut self.buffer_read);
        self.for_gaussian_cells(cx, cy, cz_, sigma, |cell, r, e| {
            let th = k[0] * r[0] + k[1] * r[1] + k[2] * r[2];
            let ph = C::from_polar(amp * e * inv / cn, th);
            for ch in 0..nc {
                for (a, &col_a) in colour.iter().enumerate().take(nco) {
                    let v = ph * col_a;
                    let o = cell * stride + 2 * (ch * nco + a);
                    buf[o] += v.re as f32;
                    buf[o + 1] += v.im as f32;
                }
            }
        });
        self.buffer_read = buf;
    }

    /// H = ½Σ Ẽ(t−½)·Ẽ(t+½) + W(t): la energía del leapfrog, que se conserva exactamente en la
    /// parte cuadrática. Con ½Σ|Ẽ|² a secas aparece un desfase O((ω·dt)²) de los modos
    /// ultravioleta que parece una deriva. Ẽ(t+½) = Ẽ(t−½) + F(U(t))/s.
    pub(crate) fn ym_energy(&mut self) -> f64 {
        let n = self.n;
        let s = self.em.substeps.max(1) as f64;
        let sync = self.em.mode == 2;
        if sync {
            self.ym_compute_force();
        }
        let e2: f64 = if sync {
            self.ym.e.iter().zip(self.ym.force.iter()).map(|(e, f)| e * (e + f / s)).sum()
        } else {
            self.ym.e.iter().map(|v| v * v).sum()
        };
        let mut w = 0.0;
        if self.ym.n == 2 {
            let u = &self.ym.u;
            for i in 0..n {
                for a in 0..self.dim {
                    let ia = self.nb(i, a, 1);
                    let qa = quat_load(&u[8 * (a * n + i)..8 * (a * n + i) + 8]);
                    for b in (a + 1)..self.dim {
                        let ib = self.nb(i, b, 1);
                        let qb = quat_load(&u[8 * (b * n + i)..8 * (b * n + i) + 8]);
                        let qa_b = quat_load(&u[8 * (a * n + ib)..8 * (a * n + ib) + 8]);
                        let qb_a = quat_load(&u[8 * (b * n + ia)..8 * (b * n + ia) + 8]);
                        // Re Tr((U_a(r+b)·U_b(r))† · (U_b(r+a)·U_a(r))) = 2 · (q1 · q2)
                        let q1 = quat_mul(&qa_b, &qb);
                        let q2 = quat_mul(&qb_a, &qa);
                        let tr_re = 2.0 * (q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]);
                        w += 2.0 - tr_re;
                    }
                }
            }
        } else {
            for i in 0..n {
                for a in 0..self.dim {
                    for b in (a + 1)..self.dim {
                        w += self.ym.n as f64 - self.ym_plaq_p(i, a, b).trace().re;
                    }
                }
            }
        }
        0.5 * e2 + 2.0 * self.em.kappa * w
    }

    /// Carga de color de cada solitón por unidad de norma (la rellena analyze_solitons).
    pub(crate) fn ym_soliton_colours(&mut self) {
        if self.ncol <= 1 {
            return;
        }
        let ng = self.ym.ng;
        let count = self.sol.count;
        if self.ym.sol_colour.len() < crate::MAX_SOLITONS * 8 {
            self.ym.sol_colour.resize(crate::MAX_SOLITONS * 8, 0.0);
        }
        // Limpiar todo el búfer para no dejar cola obsoleta cuando `count < prev_count` o `count == 0` (P2-12).
        self.ym.sol_colour.fill(0.0);
        if count == 0 || self.sol.labels.len() != self.n {
            return;
        }
        let mut rho = [0.0f64; 8];
        let mut acc = vec![0.0f64; count * ng];
        for i in 0..self.n {
            let l = self.sol.labels[i];
            if l < 0 || (l as usize) >= count {
                continue;
            }
            self.colour_density(i, &mut rho);
            for c in 0..ng {
                acc[l as usize * ng + c] += rho[c];
            }
        }
        for s in 0..count {
            let norm = self.sol.stats[s * crate::SOLITON_FIELDS + 1] as f64;
            for c in 0..ng {
                self.ym.sol_colour[s * ng + c] = if norm > 0.0 { (acc[s * ng + c] / norm) as f32 } else { 0.0 };
            }
        }
    }
}
