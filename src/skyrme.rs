//! Skyrmiones (§2.26, escenario 8): bariones como solitones topológicos de un campo clásico de piones
//! U(x) ∈ SU(2), con φ un vector unitario de 4 componentes (U = φ₀ + iφ·τ). En unidades de Manton la
//! energía es E = ∫ [Σ_i ∂_iφ·∂_iφ + ½((Σ_i a_ii)² − Σ_ij a_ij²)] d³x, con a_ij = ∂_iφ·∂_jφ, y cumple
//! E ≥ 12π²·|B|; la carga es B = (1/2π²)·∫ det[φ, ∂₁φ, ∂₂φ, ∂₃φ] d³x.
//! - En la red, la derivada centrada vale 0 en k = π (los dameros no cuestan energía y el solitón se
//!   desenrolla): la energía es la media de la calculada con diferencias hacia delante y hacia atrás.
//! - Relajación: L-BFGS sobre ψ con φ = ψ/|ψ|, gradiente analítico y el vacío fijo en las dos capas
//!   del borde.
//! - El perfil radial del erizo (problema de contorno con la cola C/r² de piones sin masa) da la masa y
//!   el momento de inercia de la cuantización de Adkins, Nappi y Witten (1983).
//!
//! Es una teoría efectiva de piones, no QCD; el campo de piones se pone a mano.

use crate::util::clamp_finite;
use crate::QuantumSpacetimeUniverse;
use std::collections::VecDeque;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

pub struct Skyrme {
    pub active: bool,
    pub n: usize,
    pub h: f64,
    pub half: f64,
    /// ψ (4 por punto); φ = ψ/|ψ|.
    pub psi: Vec<f64>,
    pub free: Vec<bool>,
    pub baryons: u32,
    pub dens: Vec<f32>,
    pub centered: bool,
    pub lbfgs: Option<Lbfgs>,
    pub energy: f64,
    phi_buf: Vec<[f64; 4]>,
    gphi_buf: Vec<[f64; 4]>,
}

impl Skyrme {
    pub fn new() -> Self {
        Skyrme {
            active: false,
            n: 0,
            h: 0.15,
            half: 5.0,
            psi: Vec::new(),
            free: Vec::new(),
            baryons: 1,
            dens: Vec::new(),
            centered: false,
            lbfgs: None,
            energy: 0.0,
            phi_buf: Vec::new(),
            gphi_buf: Vec::new(),
        }
    }

    #[inline(always)]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.n + y) * self.n + x
    }

    fn phi_at(&self, i: usize) -> [f64; 4] {
        let p = &self.psi[4 * i..4 * i + 4];
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]).sqrt().max(1e-300);
        [p[0] / r, p[1] / r, p[2] / r, p[3] / r]
    }
}

#[inline(always)]
fn dot4(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Densidad de energía y su derivada respecto de los tres vectores d_i (las derivadas de φ):
/// e = Σ a_ii + ½(S² − Σ a_ij²), ∂e/∂d_i = 2d_i + 2(S·d_i − Σ_j a_ij·d_j).
#[inline(always)]
fn skyrme_density(d: &[[f64; 4]; 3], grad: Option<&mut [[f64; 4]; 3]>) -> f64 {
    let mut a = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            a[i][j] = dot4(&d[i], &d[j]);
            a[j][i] = a[i][j];
        }
    }
    let s = a[0][0] + a[1][1] + a[2][2];
    let mut t = 0.0;
    for row in &a {
        for &val in row {
            t += val * val;
        }
    }
    if let Some(g) = grad {
        for i in 0..3 {
            for c in 0..4 {
                let mut v = (2.0 + 2.0 * s) * d[i][c];
                for j in 0..3 {
                    v -= 2.0 * a[i][j] * d[j][c];
                }
                g[i][c] = v;
            }
        }
    }
    s + 0.5 * (s * s - t)
}

impl Skyrme {
    /// Energía (media de diferencias hacia delante y hacia atrás, o centrada) y gradiente
    /// respecto de ψ usando búferes `phi` y `gphi` reutilizables (sin asignaciones por paso).
    fn energy_grad_scratch(
        &self,
        psi: &[f64],
        grad: Option<&mut [f64]>,
        phi: &mut Vec<[f64; 4]>,
        gphi: &mut Vec<[f64; 4]>,
    ) -> f64 {
        let n = self.n;
        let h = self.h;
        let np = n * n * n;
        if n < 5 || psi.len() < 4 * np {
            return 0.0;
        }
        phi.resize(np, [0.0; 4]);
        for (i, slot) in phi.iter_mut().enumerate() {
            let p = &psi[4 * i..4 * i + 4];
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]).sqrt().max(1e-300);
            *slot = [p[0] / r, p[1] / r, p[2] / r, p[3] / r];
        }
        let want = grad.is_some();
        if want {
            gphi.resize(np, [0.0; 4]);
            gphi.fill([0.0; 4]);
        }
        let mut e = 0.0;
        // las dos capas del borde son vacío fijo: basta recorrer el interior 1..n−1, donde existen los
        // seis vecinos (en la capa 0 todas las diferencias se anulan)
        let strides = [1usize, n, n * n];
        let (versions, w): (&[i64], f64) = if self.centered { (&[0], 1.0) } else { (&[1, -1], 0.5) };
        let h3 = h * h * h;
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let i = self.idx(x, y, z);
                    for &s in versions {
                        let mut d = [[0.0f64; 4]; 3];
                        let mut nb = [(0usize, 0usize, 0.0f64); 3];
                        for a in 0..3 {
                            let st = strides[a];
                            let (p, m, f) = match s {
                                0 => (i + st, i - st, 1.0 / (2.0 * h)),
                                1 => (i + st, i, 1.0 / h),
                                _ => (i, i - st, 1.0 / h),
                            };
                            let (pp, pm) = (&phi[p], &phi[m]);
                            for c in 0..4 {
                                d[a][c] = (pp[c] - pm[c]) * f;
                            }
                            nb[a] = (p, m, f);
                        }
                        let mut g = [[0.0f64; 4]; 3];
                        let ed = skyrme_density(&d, if want { Some(&mut g) } else { None });
                        e += w * ed * h3;
                        if want {
                            for a in 0..3 {
                                let (p, m, f) = nb[a];
                                let k = w * h3 * f;
                                for c in 0..4 {
                                    gphi[p][c] += k * g[a][c];
                                    gphi[m][c] -= k * g[a][c];
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(gr) = grad {
            for i in 0..np {
                let p = &psi[4 * i..4 * i + 4];
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]).sqrt().max(1e-300);
                let f = &phi[i];
                let g = &gphi[i];
                let pg = dot4(f, g);
                for c in 0..4 {
                    gr[4 * i + c] = if self.free[i] { (g[c] - f[c] * pg) / r } else { 0.0 };
                }
            }
        }
        e
    }

    /// B = (1/2π²)·Σ det[φ, ∂₁φ, ∂₂φ, ∂₃φ]·h³ con derivadas centradas de cuarto orden (error O(h⁴)).
    /// Pre-normaliza φ una sola vez por sitio en vez de 13 veces por celda interior (M-12).
    pub fn charge(&self) -> f64 {
        let n = self.n;
        if n < 5 || self.psi.len() < 4 * n * n * n {
            return 0.0;
        }
        let np = n * n * n;
        let Some(mut phi) = crate::util::try_alloc_vec(np, [0.0f64; 4]) else {
            return f64::NAN;
        };
        for (i, slot) in phi.iter_mut().enumerate().take(np) {
            *slot = self.phi_at(i);
        }
        let h = self.h;
        let inv_12h = 1.0 / (12.0 * h);
        let h3 = h * h * h;
        let sy = n;
        let sz = n * n;
        let mut b = 0.0;
        for z in 2..n - 2 {
            for y in 2..n - 2 {
                let row_base = z * sz + y * sy;
                for x in 2..n - 2 {
                    let i = row_base + x;
                    let f = phi[i];
                    let dx = {
                        let (p1, p2, m1, m2) = (phi[i + 1], phi[i + 2], phi[i - 1], phi[i - 2]);
                        [0, 1, 2, 3].map(|c| (-p2[c] + 8.0 * p1[c] - 8.0 * m1[c] + m2[c]) * inv_12h)
                    };
                    let dy = {
                        let (p1, p2, m1, m2) = (phi[i + sy], phi[i + 2 * sy], phi[i - sy], phi[i - 2 * sy]);
                        [0, 1, 2, 3].map(|c| (-p2[c] + 8.0 * p1[c] - 8.0 * m1[c] + m2[c]) * inv_12h)
                    };
                    let dz = {
                        let (p1, p2, m1, m2) = (phi[i + sz], phi[i + 2 * sz], phi[i - sz], phi[i - 2 * sz]);
                        [0, 1, 2, 3].map(|c| (-p2[c] + 8.0 * p1[c] - 8.0 * m1[c] + m2[c]) * inv_12h)
                    };
                    let rows = [f, dx, dy, dz];
                    b += det4(&rows) * h3;
                }
            }
        }
        b / (2.0 * PI * PI)
    }

    /// Densidad de energía por punto coherente con `self.centered` (reutilizando `self.phi_buf`
    /// para normalizar ψ una sola vez por sitio en vez de 6–7 veces).
    pub fn refresh_density(&mut self) {
        let n = self.n;
        if n < 5 || self.psi.len() < 4 * n * n * n {
            self.dens.clear();
            return;
        }
        let h = self.h;
        let np = n * n * n;
        if !crate::util::try_resize_vec(&mut self.phi_buf, np, [0.0; 4])
            || !crate::util::try_resize_vec(&mut self.dens, np, 0.0f32)
        {
            self.dens.clear();
            return;
        }
        for (i, slot) in self.phi_buf.iter_mut().enumerate().take(np) {
            let p = &self.psi[4 * i..4 * i + 4];
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]).sqrt().max(1e-300);
            *slot = [p[0] / r, p[1] / r, p[2] / r, p[3] / r];
        }
        self.dens[..np].fill(0.0f32);
        let strides = [1usize, n, n * n];
        let inv_h = 1.0 / h;
        let inv_2h = 0.5 * inv_h;
        let phi = &self.phi_buf;
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                let row = (z * n + y) * n;
                for x in 1..n - 1 {
                    let i = row + x;
                    let acc = if self.centered {
                        let mut d = [[0.0f64; 4]; 3];
                        for a in 0..3 {
                            let st = strides[a];
                            let pp = &phi[i + st];
                            let pm = &phi[i - st];
                            for k in 0..4 {
                                d[a][k] = (pp[k] - pm[k]) * inv_2h;
                            }
                        }
                        skyrme_density(&d, None)
                    } else {
                        let f = &phi[i];
                        let mut dp = [[0.0f64; 4]; 3];
                        let mut dm = [[0.0f64; 4]; 3];
                        for a in 0..3 {
                            let st = strides[a];
                            let pp = &phi[i + st];
                            let pm = &phi[i - st];
                            for k in 0..4 {
                                dp[a][k] = (pp[k] - f[k]) * inv_h;
                                dm[a][k] = (f[k] - pm[k]) * inv_h;
                            }
                        }
                        0.5 * (skyrme_density(&dp, None) + skyrme_density(&dm, None))
                    };
                    self.dens[i] = acc as f32;
                }
            }
        }
    }
}

fn det4(m: &[[f64; 4]; 4]) -> f64 {
    let mut a = *m;
    let mut det = 1.0;
    for c in 0..4 {
        let mut piv = c;
        for r in c + 1..4 {
            if a[r][c].abs() > a[piv][c].abs() {
                piv = r;
            }
        }
        if a[piv][c].abs() < 1e-300 {
            return 0.0;
        }
        if piv != c {
            a.swap(piv, c);
            det = -det;
        }
        det *= a[c][c];
        let row_c = a[c];
        for row_r in &mut a[c + 1..4] {
            let f = row_r[c] / row_c[c];
            for (ark, &ack) in row_r[c..4].iter_mut().zip(&row_c[c..4]) {
                *ark -= f * ack;
            }
        }
    }
    det
}

/// L-BFGS con memoria m en `VecDeque`, búferes reutilizables sin duplicar `x` y retroceso Armijo.
pub struct Lbfgs {
    pub m: usize,
    pub s: VecDeque<Vec<f64>>,
    pub y: VecDeque<Vec<f64>>,
    pub g: Vec<f64>,
    pub f: f64,
    q: Vec<f64>,
    xn: Vec<f64>,
    gn: Vec<f64>,
    alpha: Vec<f64>,
    rho: Vec<f64>,
}

fn vdot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Lbfgs {
    pub fn try_new(f: f64, g: Vec<f64>, m: usize) -> Option<Self> {
        let len = g.len();
        let q = crate::util::try_alloc_vec(len, 0.0)?;
        let xn = crate::util::try_alloc_vec(len, 0.0)?;
        let gn = crate::util::try_alloc_vec(len, 0.0)?;
        Some(Lbfgs {
            m,
            s: VecDeque::with_capacity(m),
            y: VecDeque::with_capacity(m),
            g,
            f,
            q,
            xn,
            gn,
            alpha: Vec::with_capacity(m),
            rho: Vec::with_capacity(m),
        })
    }

    /// Una iteración: dirección por la doble recursión y retroceso desde el paso 1.
    /// Si `project_s3`, cada cuaternión de 4 componentes de `x` se proyecta sobre la esfera unidad S³.
    pub fn iterate(&mut self, x: &mut Vec<f64>, fun: &mut impl FnMut(&[f64], &mut [f64]) -> f64, project_s3: bool) -> bool {
        let len = x.len();
        if len == 0 || self.g.len() != len {
            return false;
        }
        let k = self.s.len();
        if !crate::util::try_resize_vec(&mut self.q, len, 0.0) {
            return false;
        }
        self.q.truncate(len);
        self.q.copy_from_slice(&self.g);
        self.alpha.resize(k, 0.0);
        self.rho.resize(k, 0.0);
        for i in (0..k).rev() {
            let sy = vdot(&self.y[i], &self.s[i]);
            if !sy.is_finite() || sy <= 1e-300 {
                self.s.clear();
                self.y.clear();
                return false;
            }
            let r = 1.0 / sy;
            self.rho[i] = r;
            let a = r * vdot(&self.s[i], &self.q);
            self.alpha[i] = a;
            for (qq, yy) in self.q.iter_mut().zip(&self.y[i]) {
                *qq -= a * yy;
            }
        }
        let gamma = if k > 0 {
            let sy_last = vdot(&self.s[k - 1], &self.y[k - 1]);
            let yy_last = vdot(&self.y[k - 1], &self.y[k - 1]);
            if !sy_last.is_finite() || !yy_last.is_finite() || sy_last <= 1e-300 || yy_last <= 1e-300 {
                self.s.clear();
                self.y.clear();
                return false;
            }
            sy_last / yy_last
        } else {
            let gg = vdot(&self.g, &self.g);
            if !gg.is_finite() || gg <= 1e-300 {
                return false;
            }
            1e-3 / gg.sqrt()
        };
        for v in self.q.iter_mut() {
            *v *= gamma;
        }
        for i in 0..k {
            let beta = self.rho[i] * vdot(&self.y[i], &self.q);
            let coef = self.alpha[i] - beta;
            for (qq, ss) in self.q.iter_mut().zip(&self.s[i]) {
                *qq += coef * ss;
            }
        }
        // dirección de descenso d = −q
        let gd = -vdot(&self.g, &self.q);
        if !gd.is_finite() || gd >= 0.0 {
            self.s.clear();
            self.y.clear();
            return false;
        }
        let mut t = 1.0;
        if !crate::util::try_resize_vec(&mut self.xn, len, 0.0) || !crate::util::try_resize_vec(&mut self.gn, len, 0.0) {
            return false;
        }
        self.xn.truncate(len);
        self.gn.truncate(len);
        for _ in 0..30 {
            for ((dst, &xi), &qi) in self.xn.iter_mut().zip(x.iter()).zip(&self.q) {
                *dst = xi - t * qi;
            }
            if project_s3 {
                let mut ok = true;
                for chunk in self.xn.as_chunks_mut::<4>().0 {
                    let r2 = chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2] + chunk[3] * chunk[3];
                    if !r2.is_finite() || r2 <= 1e-24 {
                        ok = false;
                        break;
                    }
                    let inv = 1.0 / r2.sqrt();
                    for c in chunk.iter_mut() {
                        *c *= inv;
                    }
                }
                if !ok {
                    t *= 0.5;
                    continue;
                }
            }
            let fnew = fun(&self.xn, &mut self.gn);
            if fnew.is_finite() && fnew <= self.f + 1e-4 * t * gd {
                let (mut sy, mut yy) = (0.0f64, 0.0f64);
                for (((&xni, &xi), &gni), &gi) in self.xn.iter().zip(x.iter()).zip(&self.gn).zip(&self.g).take(len) {
                    let si = xni - xi;
                    let yi = gni - gi;
                    sy += si * yi;
                    yy += yi * yi;
                }
                if sy.is_finite() && yy.is_finite() && sy > 1e-300 && yy > 1e-300 && self.m > 0 {
                    let mut sv = if self.s.len() >= self.m { self.s.pop_front().unwrap_or_default() } else { Vec::new() };
                    let mut yv = if self.y.len() >= self.m { self.y.pop_front().unwrap_or_default() } else { Vec::new() };
                    if crate::util::try_resize_vec(&mut sv, len, 0.0) && crate::util::try_resize_vec(&mut yv, len, 0.0) {
                        sv.truncate(len);
                        yv.truncate(len);
                        for i in 0..len {
                            sv[i] = self.xn[i] - x[i];
                            yv[i] = self.gn[i] - self.g[i];
                        }
                        self.s.push_back(sv);
                        self.y.push_back(yv);
                    }
                }
                std::mem::swap(x, &mut self.xn);
                std::mem::swap(&mut self.g, &mut self.gn);
                self.f = fnew;
                return true;
            }
            t *= 0.5;
        }
        self.s.clear();
        self.y.clear();
        false
    }
}

/// Perfil radial del erizo: minimiza E = 4π∫[r²f′² + 2sen²f(1 + f′²) + sen⁴f/r²]dr en [0, R] con
/// f(0) = π y la cola C/r² fuera (energía 8π·f(R)²·R, que impone f′(R) = −2f(R)/R). Devuelve (f, dr).
pub fn hedgehog_profile(r_max: f64, npts: usize) -> (Vec<f64>, f64) {
    if !r_max.is_finite() || r_max <= 0.0 || npts < 2 {
        return (Vec::new(), 0.0);
    }
    let dr = r_max / (npts - 1) as f64;
    let mut f: Vec<f64> = (0..npts).map(|i| PI * (-(i as f64 * dr) / 1.2).exp().max(1e-12)).collect();
    // energía discreta (puntos medios) y su gradiente
    let mut fun = |f: &[f64], g: &mut [f64]| -> f64 {
        let n = f.len();
        for v in g.iter_mut() {
            *v = 0.0;
        }
        let mut e = 0.0;
        for i in 0..n - 1 {
            let r = (i as f64 + 0.5) * dr;
            let fm = 0.5 * (f[i] + f[i + 1]);
            let fp = (f[i + 1] - f[i]) / dr;
            let (s, c) = fm.sin_cos();
            let s2 = s * s;
            let dens = r * r * fp * fp + 2.0 * s2 * (1.0 + fp * fp) + s2 * s2 / (r * r);
            e += 4.0 * PI * dens * dr;
            // derivadas respecto de fm y fp
            let dfm = 4.0 * PI * dr * (2.0 * 2.0 * s * c * (1.0 + fp * fp) + 4.0 * s2 * s * c / (r * r));
            let dfp = 4.0 * PI * dr * (2.0 * r * r * fp + 4.0 * s2 * fp);
            g[i] += 0.5 * dfm - dfp / dr;
            g[i + 1] += 0.5 * dfm + dfp / dr;
        }
        let rr = (n - 1) as f64 * dr;
        e += 8.0 * PI * f[n - 1] * f[n - 1] * rr;
        g[n - 1] += 16.0 * PI * f[n - 1] * rr;
        g[0] = 0.0;
        e
    };
    let mut g = vec![0.0; npts];
    let e0 = fun(&f, &mut g);
    let Some(mut opt) = Lbfgs::try_new(e0, g, 20) else {
        return (Vec::new(), 0.0);
    };
    for _ in 0..20000 {
        let fx = opt.f;
        if !opt.iterate(&mut f, &mut fun, false) && !opt.iterate(&mut f, &mut fun, false) {
            break;
        }
        if (fx - opt.f).abs() < 1e-15 * fx.abs() {
            break;
        }
    }
    // Newton sobre las ecuaciones discretas (jacobiano tridiagonal por diferencias en tres colores),
    // hasta que el gradiente se anule: la energía converge mucho antes que la cola del perfil
    let n = f.len();
    let mut g = vec![0.0; n];
    let mut lo = vec![0.0; n];
    let mut di = vec![0.0; n];
    let mut up = vec![0.0; n];
    let mut gp = vec![0.0; n];
    let mut fp = vec![0.0; n];
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    let mut dx = vec![0.0; n];
    for _ in 0..60 {
        fun(&f, &mut g);
        let gmax = g[1..].iter().fold(0.0f64, |m, v| crate::util::max_propagating_nan(m, v.abs()));
        if !gmax.is_finite() || gmax < 1e-13 {
            break;
        }
        let eps = 1e-7;
        lo.fill(0.0);
        di.fill(0.0);
        up.fill(0.0);
        for c in 0..3 {
            fp.copy_from_slice(&f);
            for i in (1..n).filter(|i| i % 3 == c) {
                fp[i] += eps;
            }
            fun(&fp, &mut gp);
            for i in (1..n).filter(|i| i % 3 == c) {
                di[i] = (gp[i] - g[i]) / eps;
                if i + 1 < n {
                    lo[i + 1] = (gp[i + 1] - g[i + 1]) / eps;
                }
                if i > 1 {
                    up[i - 1] = (gp[i - 1] - g[i - 1]) / eps;
                }
            }
        }
        // Thomas en los índices 1..n (f₀ = π fijo)
        cp.fill(0.0);
        dp.fill(0.0);
        let mut singular = false;
        for i in 1..n {
            let m = di[i] - if i > 1 { lo[i] * cp[i - 1] } else { 0.0 };
            if !m.is_finite() || m.abs() <= 1e-30 {
                singular = true;
                break;
            }
            cp[i] = up[i] / m;
            dp[i] = (-g[i] - if i > 1 { lo[i] * dp[i - 1] } else { 0.0 }) / m;
        }
        if singular {
            break;
        }
        dx.fill(0.0);
        for i in (1..n).rev() {
            dx[i] = dp[i] - if i + 1 < n { cp[i] * dx[i + 1] } else { 0.0 };
        }
        if dx[1..].iter().any(|v| !v.is_finite()) {
            break;
        }
        for i in 1..n {
            f[i] += dx[i];
        }
    }
    (f, dr)
}

/// Cuantización semiclásica de Adkins, Nappi y Witten con el perfil radial: [E/12π², Λ, e, F_π (MeV),
/// masa clásica (MeV), radio isoescalar (fm), C de la cola].
pub fn anw_quantization(r_max: f64, npts: usize) -> Vec<f64> {
    let (f, dr) = hedgehog_profile(r_max, npts);
    let n = f.len();
    if n < 2 || !dr.is_finite() || dr <= 0.0 {
        return vec![f64::NAN; 7];
    }
    let (mut e, mut lam, mut r2) = (0.0, 0.0, 0.0);
    for i in 0..n - 1 {
        let r = (i as f64 + 0.5) * dr;
        let fm = 0.5 * (f[i] + f[i + 1]);
        let fp = (f[i + 1] - f[i]) / dr;
        let s2 = fm.sin().powi(2);
        e += 4.0 * PI * (r * r * fp * fp + 2.0 * s2 * (1.0 + fp * fp) + s2 * s2 / (r * r)) * dr;
        // Λ de ANW en sus unidades (r̃ = 2r): 8∫r²sen²f(1 + f′² + sen²f/r²)dr
        lam += 8.0 * r * r * s2 * (1.0 + fp * fp + s2 / (r * r)) * dr;
        // ⟨r²⟩ de la densidad bariónica, −(2/π)∫r²sen²f·f′dr (en unidades de Manton)
        r2 += -(2.0 / PI) * r * r * s2 * fp * dr;
    }
    let rr = (n - 1) as f64 * dr;
    e += 8.0 * PI * f[n - 1] * f[n - 1] * rr;
    let c_tail = f[n - 1] * rr * rr;
    // cola C/r² fuera de R: aporta 8∫_R^∞ r²·(C/r²)² dr = 8C²/R al momento de inercia
    lam += 8.0 * c_tail * c_tail / rr;
    let e_norm = e / (12.0 * PI * PI);
    // M = E·F_π/(4e) = m̃·F_π/e
    let mtil = e / 4.0;
    if !mtil.is_finite() || mtil <= 0.0 || !lam.is_finite() || lam <= 0.0 {
        return vec![f64::NAN; 7];
    }
    let (mn, md) = (938.9, 1232.0);
    let lambda_mev = 3.0 / (2.0 * (md - mn));
    let mass = mn - 3.0 / (8.0 * lambda_mev);
    let fpi_over_e = mass / mtil;
    let e3fpi = (2.0 * PI / 3.0) * lam / lambda_mev;
    let ee = (e3fpi / fpi_over_e).max(0.0).powf(0.25);
    let fpi = fpi_over_e * ee;
    let radius = if ee * fpi > 0.0 { (4.0 * r2).max(0.0).sqrt() / (ee * fpi) * 197.327 } else { f64::NAN };
    vec![e_norm, lam, ee, fpi, mass, radius, c_tail]
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.26 (escenario 8): erizo (B = 1) o dos erizos a ±1,4 en x con isorrotación relativa de π
    /// alrededor de z (el canal atractivo, B = 2), perfil inicial tosco f = π·e^{−r/1,2}, en una malla
    /// cúbica de ±half_box con paso h. El vacío queda fijo en las dos capas del borde.
    pub fn skyrme_init(&mut self, baryons: u32, h: f32, half_box: f32) {
        let _ = self.skyrme_init_inner(baryons, h, half_box);
    }
}

impl QuantumSpacetimeUniverse {
    pub(crate) fn skyrme_init_inner(&mut self, baryons: u32, h: f32, half_box: f32) -> bool {
        let mut h = clamp_finite(h as f64, 0.05, 5.0, 0.15);
        let half = clamp_finite(half_box as f64, 1.0, 20.0, 5.0);
        let n_raw = (2.0 * half / h).round() as usize + 1;
        let n = n_raw.clamp(5, 61);
        // Ajustar siempre h = 2·half/(n - 1) para garantizar caja simétrica exacta [-half, +half]
        h = 2.0 * half / (n - 1) as f64;
        // Huella estimada: psi (4 f64) + grad (4 f64) + dens (f32) + free (bool) + historial L-BFGS (~64 f64)
        let est_sky = n
            .checked_mul(n)
            .and_then(|n2| n2.checked_mul(n))
            .and_then(|np| np.checked_mul(72 * std::mem::size_of::<f64>() + std::mem::size_of::<f32>() + 1));
        if !self.check_mode_budget(est_sky, "el modelo de Skyrme") {
            return false;
        }
        let np = n * n * n;
        let (Some(psi), Some(free), Some(mut g), Some(mut phi_buf), Some(mut gphi_buf), Some(dens)) = (
            crate::util::try_alloc_vec(4 * np, 0.0f64),
            crate::util::try_alloc_vec(np, false),
            crate::util::try_alloc_vec(4 * np, 0.0f64),
            crate::util::try_alloc_vec(np, [0.0f64; 4]),
            crate::util::try_alloc_vec(np, [0.0f64; 4]),
            crate::util::try_alloc_vec(np, 0.0f32),
        ) else {
            self.set_message("Memoria insuficiente para asignar el modelo de Skyrme.");
            return false;
        };
        let mut sky = Skyrme::new();
        sky.n = n;
        sky.h = h;
        sky.half = half;
        sky.baryons = baryons.clamp(1, 2);
        sky.psi = psi;
        sky.free = free;
        sky.dens = dens;
        let hedgehog = |x: f64, y: f64, z: f64| -> [f64; 4] {
            let r = (x * x + y * y + z * z).sqrt();
            let f = PI * (-r / 1.2).exp();
            let (s, c) = f.sin_cos();
            if r < 1e-12 {
                return [c, 0.0, 0.0, s];
            }
            [c, s * x / r, s * y / r, s * z / r]
        };
        // producto de cuaterniones SU(2) en base de Pauli (φ₀ + iφ·τ)(χ₀ + iχ·τ) via `sun::quat_mul`
        for zi in 0..n {
            for yi in 0..n {
                for xi in 0..n {
                    let (x, y, z) = (-half + xi as f64 * h, -half + yi as f64 * h, -half + zi as f64 * h);
                    let i = (zi * n + yi) * n + xi;
                    let border = [xi, yi, zi].iter().any(|&c| c < 2 || c >= n - 2);
                    sky.free[i] = !border;
                    let phi = if border {
                        [1.0, 0.0, 0.0, 0.0]
                    } else if sky.baryons == 1 {
                        hedgehog(x, y, z)
                    } else {
                        // U₁(x − a)·C·U₀(x + a)·C†, C = rotación de π alrededor de z: (π₁, π₂, π₃) → (−π₁, −π₂, π₃)
                        let a = hedgehog(x - 1.4, y, z);
                        let b = hedgehog(x + 1.4, y, z);
                        crate::sun::quat_mul(&a, &[b[0], -b[1], -b[2], b[3]])
                    };
                    sky.psi[4 * i..4 * i + 4].copy_from_slice(&phi);
                }
            }
        }
        sky.active = true;
        let f = sky.energy_grad_scratch(&sky.psi, Some(&mut g), &mut phi_buf, &mut gphi_buf);
        sky.phi_buf = phi_buf;
        sky.gphi_buf = gphi_buf;
        sky.energy = f;
        let m_hist = if n > 45 { 5 } else { 10 };
        // Reservar L-BFGS ANTES de mutar el escenario activo para atomicidad ante OOM (P1-4).
        let Some(opt) = Lbfgs::try_new(f, g, m_hist) else {
            self.set_message("Memoria insuficiente para asignar el modelo de Skyrme.");
            return false;
        };
        sky.lbfgs = Some(opt);
        sky.refresh_density();
        if self.scenario != 8
            || self.sm.active
            || self.higgs.mode != 0
            || self.fl.active
            || self.sw.active
            || self.ncol > 1
        {
            self.set_scenario_core(8, false);
        }
        self.scenario = 8;
        self.t = 0;
        self.scenario_state = crate::ScenarioState::Skyrme(Box::new(sky));
        self.sync_engine();
        true
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {

    /// L-BFGS con la energía de diferencias hacia delante y hacia atrás (o centrada, para ver el
    /// desenrollado); devuelve `(E/(12π²·B), iteraciones_ejecutadas)`.
    pub(crate) fn skyrme_relax_counted(&mut self, iterations: u32) -> (f64, u32) {
        let Some(sky) = self.scenario_state.skyrme_mut() else {
            return (f64::NAN, 0);
        };
        if !sky.active || sky.n < 5 {
            return (f64::NAN, 0);
        }
        #[cfg(target_arch = "wasm32")]
        let iterations = iterations.min(200);
        #[cfg(not(target_arch = "wasm32"))]
        let iterations = iterations.min(2000);
        let m_hist = if sky.n > 45 { 5 } else { 10 };
        let mut psi = std::mem::take(&mut sky.psi);
        let mut phi_buf = std::mem::take(&mut sky.phi_buf);
        let mut gphi_buf = std::mem::take(&mut sky.gphi_buf);
        let mut opt = match sky.lbfgs.take() {
            Some(o) => o,
            None => {
                let Some(mut g) = crate::util::try_alloc_vec(psi.len(), 0.0) else {
                    sky.psi = psi;
                    sky.phi_buf = phi_buf;
                    sky.gphi_buf = gphi_buf;
                    return (f64::NAN, 0);
                };
                let f = sky.energy_grad_scratch(&psi, Some(&mut g), &mut phi_buf, &mut gphi_buf);
                let Some(o) = Lbfgs::try_new(f, g, m_hist) else {
                    sky.psi = psi;
                    sky.phi_buf = phi_buf;
                    sky.gphi_buf = gphi_buf;
                    return (f64::NAN, 0);
                };
                o
            }
        };
        let mut ran = 0u32;
        {
            let sky_ref = &*sky;
            let mut fun = |x: &[f64], g: &mut [f64]| sky_ref.energy_grad_scratch(x, Some(g), &mut phi_buf, &mut gphi_buf);
            for _ in 0..iterations {
                if !opt.iterate(&mut psi, &mut fun, true) && !opt.iterate(&mut psi, &mut fun, true) {
                    break;
                }
                ran += 1;
            }
        }
        sky.psi = psi;
        sky.phi_buf = phi_buf;
        sky.gphi_buf = gphi_buf;
        sky.energy = opt.f;
        sky.lbfgs = Some(opt);
        sky.refresh_density();
        (sky.energy / (12.0 * PI * PI * sky.baryons as f64), ran)
    }

    /// L-BFGS con la energía de diferencias hacia delante y hacia atrás (o centrada, para ver el
    /// desenrollado); devuelve E/(12π²·B).
    pub fn skyrme_relax(&mut self, iterations: u32) -> f64 {
        self.skyrme_relax_counted(iterations).0
    }

    /// Usa la derivada centrada (segundo orden) en lugar de la media de las dos laterales: con ella los
    /// dameros no cuestan energía y el solitón se desenrolla.
    pub fn skyrme_set_centered(&mut self, centered: bool) {
        let Some(sky) = self.scenario_state.skyrme_mut() else {
            return;
        };
        sky.centered = centered;
        if !sky.active || sky.n < 5 {
            return;
        }
        let mut phi_buf = std::mem::take(&mut sky.phi_buf);
        let mut gphi_buf = std::mem::take(&mut sky.gphi_buf);
        let Some(mut g) = crate::util::try_alloc_vec(sky.psi.len(), 0.0) else {
            sky.phi_buf = phi_buf;
            sky.gphi_buf = gphi_buf;
            sky.lbfgs = None;
            return;
        };
        let f = sky.energy_grad_scratch(&sky.psi, Some(&mut g), &mut phi_buf, &mut gphi_buf);
        sky.phi_buf = phi_buf;
        sky.gphi_buf = gphi_buf;
        sky.energy = f;
        let m_hist = if sky.n > 45 { 5 } else { 10 };
        sky.lbfgs = Lbfgs::try_new(f, g, m_hist);
        sky.refresh_density();
    }

    /// B = (1/2π²)∫det[φ, ∂₁φ, ∂₂φ, ∂₃φ] (derivadas centradas).
    pub fn skyrme_charge(&self) -> f64 {
        let Some(sky) = self.scenario_state.skyrme() else {
            return 0.0;
        };
        if !sky.active || sky.n < 5 {
            return 0.0;
        }
        sky.charge()
    }

    /// E/12π² de la configuración actual (por barión).
    pub fn skyrme_energy(&self) -> f64 {
        let Some(sky) = self.scenario_state.skyrme() else {
            return 0.0;
        };
        sky.energy / (12.0 * PI * PI * sky.baryons as f64)
    }

    /// Segundos momentos de la densidad de energía respecto de su centro: [⟨x²⟩, ⟨y²⟩, ⟨z²⟩, densidad en
    /// el centro, densidad máxima].
    pub fn skyrme_moments(&self) -> Vec<f64> {
        let Some(s) = self.scenario_state.skyrme() else {
            return vec![0.0; 5];
        };
        if !s.active || s.n < 5 || s.dens.len() < s.n * s.n * s.n {
            return vec![0.0; 5];
        }
        let n = s.n;
        let (mut w, mut cen) = (0.0, [0.0f64; 3]);
        let mut dmax = 0.0f64;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let d = s.dens[(z * n + y) * n + x] as f64;
                    let c = [-s.half + x as f64 * s.h, -s.half + y as f64 * s.h, -s.half + z as f64 * s.h];
                    w += d;
                    for a in 0..3 {
                        cen[a] += d * c[a];
                    }
                    dmax = crate::util::max_propagating_nan(dmax, d);
                }
            }
        }
        let c = n / 2;
        let center_d = s.dens[(c * n + c) * n + c] as f64;
        if w > 1e-30 {
            for ca in &mut cen {
                *ca /= w;
            }
            let mut m = [0.0f64; 3];
            for z in 0..n {
                for y in 0..n {
                    for x in 0..n {
                        let d = s.dens[(z * n + y) * n + x] as f64;
                        let pos = [-s.half + x as f64 * s.h, -s.half + y as f64 * s.h, -s.half + z as f64 * s.h];
                        for a in 0..3 {
                            let da = pos[a] - cen[a];
                            m[a] += d * da * da;
                        }
                    }
                }
            }
            vec![m[0] / w, m[1] / w, m[2] / w, center_d, dmax]
        } else {
            vec![0.0, 0.0, 0.0, center_d, dmax]
        }
    }

    /// Lado de la malla de Skyrme (puntos).
    pub fn skyrme_grid(&self) -> u32 {
        self.scenario_state.skyrme().map_or(0, |s| s.n as u32)
    }

    /// Perfil radial del erizo (R = 30, 6001 puntos) y la cuantización de Adkins, Nappi y Witten:
    /// [E/12π², Λ, e, F_π, masa clásica, radio isoescalar, C].
    pub fn skyrme_radial_quantization(&mut self) -> *const f64 {
        self.batch.sky_quant = anw_quantization(30.0, 6001);
        crate::util::slice_ptr_or_null(&self.batch.sky_quant)
    }

    /// Longitud en `f64` del resultado de `skyrme_radial_quantization`.
    pub fn skyrme_radial_quantization_len(&self) -> u32 {
        self.batch.sky_quant.len() as u32
    }
}
