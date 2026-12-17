//! Núcleos de materia oscura 3D (§2.6): ecuaciones radiales de Lane–Emden (Thomas–Fermi con
//! saturación) y Gross–Pitaevskii–Poisson en tiempo imaginario, inyección en la malla periódica
//! y medición del radio de media densidad `R½`.

use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

/// Lane–Emden con saturación, h″ + 2h′/r = −4πγ·(ρ(h) − ⟨ρ⟩), desde h(0) = |g|·f(ρ₀) hasta h = 0
/// (RK4, paso 0,002). `mean` = ⟨ρ⟩ restada (0 en el espacio infinito). Devuelve (r, ρ, borde).
fn lane_emden(ga: f64, gamma: f64, rho0: f64, emax: f64, mean: f64) -> (Vec<f64>, Vec<f64>, f64) {
    if !ga.is_finite()
        || ga <= 0.0
        || !gamma.is_finite()
        || gamma <= 0.0
        || !rho0.is_finite()
        || rho0 <= 0.0
        || !emax.is_finite()
        || emax <= 0.0
        || !mean.is_finite()
    {
        return (vec![0.0], vec![0.0], f64::NAN);
    }
    let f = |rho: f64| rho / (1.0 + rho / emax);
    let rho_of_h = |h: f64| {
        let s = (h / ga).max(0.0);
        if s >= emax {
            f64::INFINITY
        } else {
            s / (1.0 - s / emax)
        }
    };
    let h0 = ga * f(rho0);
    let dr = 0.002;
    let mut r = 1e-6;
    let mut y = [h0, -4.0 * PI * gamma * (rho0 - mean) * r / 3.0];
    let rhs = |r: f64, y: [f64; 2]| -> [f64; 2] { [y[1], -4.0 * PI * gamma * (rho_of_h(y[0]) - mean) - 2.0 * y[1] / r] };
    let mut tf_r = vec![0.0];
    let mut tf_rho = vec![rho0];
    let mut edge = f64::NAN;
    #[cfg(target_arch = "wasm32")]
    let max_iters = 60_000usize;
    #[cfg(not(target_arch = "wasm32"))]
    let max_iters = 200_000usize;
    let mut iters = 0usize;
    while r < 1e4 && iters < max_iters {
        iters += 1;
        let k1 = rhs(r, y);
        let k2 = rhs(r + 0.5 * dr, [y[0] + 0.5 * dr * k1[0], y[1] + 0.5 * dr * k1[1]]);
        let k3 = rhs(r + 0.5 * dr, [y[0] + 0.5 * dr * k2[0], y[1] + 0.5 * dr * k2[1]]);
        let k4 = rhs(r + dr, [y[0] + dr * k3[0], y[1] + dr * k3[1]]);
        let yn = [
            y[0] + dr / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            y[1] + dr / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        ];
        if !yn[0].is_finite() || !yn[1].is_finite() {
            break;
        }
        if yn[0] <= 0.0 {
            let denom = y[0] - yn[0];
            edge = if denom.abs() > 1e-30 { r + dr * y[0] / denom } else { r };
            tf_r.push(edge);
            tf_rho.push(0.0);
            break;
        }
        y = yn;
        r += dr;
        tf_r.push(r);
        tf_rho.push(rho_of_h(y[0]));
    }
    (tf_r, tf_rho, edge)
}

fn shell_mass(tf_r: &[f64], tf_rho: &[f64]) -> f64 {
    let mut n = 0.0;
    for i in 1..tf_r.len() {
        let (a, b) = (tf_r[i - 1], tf_r[i]);
        n += 0.5 * (4.0 * PI * a * a * tf_rho[i - 1] + 4.0 * PI * b * b * tf_rho[i]) * (b - a);
    }
    n
}

pub(crate) type ThomasFermiProfiles = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Thomas–Fermi con saturación y GP–Poisson radial: [N, borde TF, R½ TF, R½ GP, ρ₀ GP], con R½ el
/// radio en que la densidad baja a la mitad de la central.
pub(crate) fn thomas_fermi_profiles(g: f64, gamma: f64, mass_eff: f64, rho0: f64, emax: f64) -> ThomasFermiProfiles {
    if !g.is_finite()
        || !gamma.is_finite()
        || gamma <= 0.0
        || !mass_eff.is_finite()
        || mass_eff <= 0.0
        || !rho0.is_finite()
        || rho0 <= 0.0
        || !emax.is_finite()
        || emax <= 0.0
    {
        return (vec![f64::NAN; 5], Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let ga = g.abs().clamp(1e-8, 1e3);
    let gamma = gamma.clamp(1e-8, 1e3);
    let mass_eff = mass_eff.clamp(1e-4, 1e4);
    let rho0 = rho0.clamp(1e-6, 1e3);
    let f = |rho: f64| rho / (1.0 + rho / emax);
    let (tf_r, tf_rho, edge) = lane_emden(ga, gamma, rho0, emax, 0.0);
    let n_tf = shell_mass(&tf_r, &tf_rho);
    let half_radius = |rs: &[f64], rho: &[f64]| -> f64 {
        if rho.is_empty() || !rho[0].is_finite() || rho[0] <= 0.0 {
            return f64::NAN;
        }
        let target = 0.5 * rho[0];
        for i in 1..rs.len() {
            if rho[i] <= target {
                let d = rho[i - 1] - rho[i];
                let t = if d.abs() > 1e-30 { (rho[i - 1] - target) / d } else { 0.0 };
                return rs[i - 1] + t * (rs[i] - rs[i - 1]);
            }
        }
        f64::NAN
    };
    let rh_tf = half_radius(&tf_r, &tf_rho);
    // GP radial en una malla escalonada r_i = (i + ½)h hasta 3·borde, Dirichlet fuera
    let rmax = 3.0 * if edge.is_finite() && edge > 0.0 { edge } else { 30.0 };
    let n_raw = (rmax / 0.05) as usize;
    let n = n_raw.clamp(4, 2048);
    let hh = if n != n_raw { rmax / n as f64 } else { 0.05 };
    let rg: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * hh).collect();
    let interp_tf = |x: f64| -> f64 {
        let Some(&r_end) = tf_r.last() else {
            return 0.0;
        };
        if tf_r.len() < 2 || x >= r_end {
            return 0.0;
        }
        let i = tf_r.partition_point(|&v| v < x).max(1);
        let d = tf_r[i] - tf_r[i - 1];
        let t = if d.abs() > 1e-30 { (x - tf_r[i - 1]) / d } else { 0.0 };
        tf_rho[i - 1] + t * (tf_rho[i] - tf_rho[i - 1])
    };
    let mut u: Vec<f64> = rg.iter().map(|&x| (interp_tf(x) + 1e-10).sqrt()).collect();
    let rho0_est = tf_rho.first().copied().unwrap_or(0.0).max(0.0);
    let pot_scale = (ga * f(rho0_est)).abs().max(gamma * n_tf / edge.max(1.0)).max(0.2);
    let dt = (1.0 / pot_scale).clamp(0.05, 5.0);
    let k2m = 1.0 / (2.0 * mass_eff);
    let mut lo = vec![0.0; n];
    let mut di = vec![0.0; n];
    let mut up = vec![0.0; n];
    for i in 0..n {
        let rp = (i as f64 + 1.0) * hh;
        let rm = i as f64 * hh;
        let den = rg[i] * rg[i] * hh * hh;
        di[i] = 1.0 + dt * k2m * (rp * rp + rm * rm) / den;
        if i + 1 < n {
            up[i] = -dt * k2m * rp * rp / den;
        } else {
            di[i] += dt * k2m * rp * rp / den;
        }
        if i > 0 {
            lo[i] = -dt * k2m * rm * rm / den;
        }
    }
    let wv: Vec<f64> = rg.iter().map(|&x| 4.0 * PI * x * x * hh).collect();
    let mut phi = vec![0.0; n];
    let mut rhs_v = vec![0.0; n];
    // Factorización LU de Thomas precalculada una sola vez (la matriz tridiagonal es constante)
    let mut cp = vec![0.0; n];
    let mut inv_den = vec![0.0; n];
    let mut thomas_ok = di[0].abs() > 1e-30 && di[0].is_finite();
    if thomas_ok {
        inv_den[0] = 1.0 / di[0];
        cp[0] = up[0] * inv_den[0];
        for i in 1..n {
            let den = di[i] - lo[i] * cp[i - 1];
            if !(den.abs() > 1e-30 && den.is_finite()) {
                thomas_ok = false;
                break;
            }
            inv_den[i] = 1.0 / den;
            cp[i] = up[i] * inv_den[i];
        }
    }
    #[cfg(target_arch = "wasm32")]
    let max_gp_iters = 15_000usize;
    #[cfg(not(target_arch = "wasm32"))]
    let max_gp_iters = 80_000usize;
    let mut prev_diff = f64::INFINITY;
    let mut relax = 1.0f64;
    if thomas_ok {
        for it in 0..max_gp_iters {
            let mut inner = 0.0;
            for i in 0..n {
                let rho = u[i] * u[i];
                phi[i] = (inner + 0.5 * rho * wv[i]) / rg[i];
                inner += rho * wv[i];
            }
            let mut outer = 0.0;
            for i in (0..n).rev() {
                let rho = u[i] * u[i];
                let own = rho * 4.0 * PI * rg[i] * hh;
                phi[i] += outer + 0.5 * own;
                outer += own;
            }
            let mut pot_min = f64::INFINITY;
            for i in 0..n {
                let rho = u[i] * u[i];
                let p = ga * f(rho) - gamma * phi[i];
                rhs_v[i] = p;
                if p < pot_min {
                    pot_min = p;
                }
            }
            if !pot_min.is_finite() {
                break;
            }
            for i in 0..n {
                rhs_v[i] = u[i] * (-dt * (rhs_v[i] - pot_min)).exp();
            }
            rhs_v[0] *= inv_den[0];
            for i in 1..n {
                rhs_v[i] = (rhs_v[i] - lo[i] * rhs_v[i - 1]) * inv_den[i];
            }
            for i in (0..n - 1).rev() {
                rhs_v[i] -= cp[i] * rhs_v[i + 1];
            }
            let nn: f64 = rhs_v.iter().zip(&wv).map(|(a, w)| a * a * w).sum();
            if !(nn > 1e-300 && nn.is_finite()) {
                break;
            }
            let s = (n_tf / nn).sqrt();
            let mut raw_diff = 0.0f64;
            for i in 0..n {
                raw_diff = raw_diff.max((rhs_v[i] * s - u[i]).abs());
            }
            if it > 40 && raw_diff > prev_diff * 1.02 {
                relax = (relax * 0.7).max(0.15);
            }
            prev_diff = raw_diff;
            let mut diff = 0.0f64;
            for i in 0..n {
                let v_next = (1.0 - relax) * u[i] + relax * (rhs_v[i] * s);
                diff = diff.max((v_next - u[i]).abs());
                u[i] = v_next;
            }
            if relax < 1.0 {
                let nn2: f64 = u.iter().zip(&wv).map(|(a, w)| a * a * w).sum();
                if nn2 > 1e-300 && nn2.is_finite() {
                    let s2 = (n_tf / nn2).sqrt();
                    for ui in &mut u {
                        *ui *= s2;
                    }
                }
            }
            if it > 200 && raw_diff < 1e-12 && diff < 1e-12 {
                break;
            }
        }
    }
    let gp_rho: Vec<f64> = u.iter().map(|v| v * v).collect();
    let rh_gp = half_radius(&rg, &gp_rho);
    (vec![n_tf, edge, rh_tf, rh_gp, gp_rho[0]], tf_r, tf_rho, rg, gp_rho)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.6: problema radial en el espacio infinito: [N, borde TF, R½ TF, R½ GP, ρ₀ GP].
    pub fn thomas_fermi_radial(&mut self, g: f32, gamma: f32, mass_eff: f32, rho0: f32) -> *const f64 {
        let (res, ..) = thomas_fermi_profiles(g as f64, gamma as f64, mass_eff as f64, rho0 as f64, self.e_max as f64);
        self.batch.tf_radial = res;
        crate::util::slice_ptr_or_null(&self.batch.tf_radial)
    }

    /// Longitud en `f64` del resultado de `thomas_fermi_radial`.
    pub fn thomas_fermi_radial_len(&self) -> u32 {
        self.batch.tf_radial.len() as u32
    }

    /// Perfiles del último cálculo radial: [n_TF, r_TF…, ρ_TF…, n_GP, r_GP…, ρ_GP…] (para dibujar).
    pub fn thomas_fermi_profiles(&self, g: f32, gamma: f32, mass_eff: f32, rho0: f32) -> Vec<f64> {
        let (_, tr, trho, gr, grho) = thomas_fermi_profiles(g as f64, gamma as f64, mass_eff as f64, rho0 as f64, self.e_max as f64);
        let step_t = (tr.len() / 400).max(1);
        let step_g = (gr.len() / 400).max(1);
        let tsel: Vec<usize> = (0..tr.len()).step_by(step_t).collect();
        let gsel: Vec<usize> = (0..gr.len()).step_by(step_g).collect();
        let mut out = vec![tsel.len() as f64];
        out.extend(tsel.iter().map(|&i| tr[i]));
        out.extend(tsel.iter().map(|&i| trho[i]));
        out.push(gsel.len() as f64);
        out.extend(gsel.iter().map(|&i| gr[i]));
        out.extend(gsel.iter().map(|&i| grho[i]));
        out
    }
}

impl QuantumSpacetimeUniverse {
    /// Carga el perfil de Thomas–Fermi con saturación de ρ₀ (espinor simétrico) centrado en la malla:
    /// el de la caja periódica, con ⟨ρ⟩ = N/V restada en la fuente (autoconsistente), como el Poisson
    /// de red. Devuelve [N, borde, R½].
    pub fn seed_thomas_fermi(&mut self, rho0: f32) -> Vec<f64> {
        let gamma = self.grav.gamma_eff() as f64;
        if self.dim != 3
            || self.engine != crate::ActiveEngine::Grover
            || !rho0.is_finite()
            || rho0 <= 0.0
            || !gamma.is_finite()
            || gamma <= 0.0
            || !self.g.is_finite()
            || self.g >= 0.0
            || !(self.e_max > 0.0 && self.e_max.is_finite())
        {
            return vec![f64::NAN; 3];
        }
        let ga = (-self.g as f64).clamp(1e-8, 1e3);
        let rho0_clamped = (rho0 as f64).clamp(1e-6, 1e3);
        let gamma_clamped = gamma.clamp(1e-8, 1e3);
        let vol = self.n as f64;
        let mut mean = 0.0;
        let (mut tr, mut trho, mut edge) = lane_emden(ga, gamma_clamped, rho0_clamped, self.e_max as f64, mean);
        for _ in 0..6 {
            mean = shell_mass(&tr, &trho) / vol;
            if !mean.is_finite() || mean >= rho0_clamped {
                return vec![f64::NAN; 3];
            }
            (tr, trho, edge) = lane_emden(ga, gamma_clamped, rho0_clamped, self.e_max as f64, mean);
        }
        let n_tf = shell_mass(&tr, &trho);
        if !n_tf.is_finite() {
            return vec![f64::NAN; 3];
        }
        let rh = if trho.len() >= 2 && trho[0].is_finite() && trho[0] > 0.0 {
            let target = 0.5 * trho[0];
            match trho.iter().position(|&v| v <= target) {
                Some(idx) if idx >= 1 => {
                    let d = trho[idx - 1] - trho[idx];
                    let t = if d.abs() > 1e-30 { (trho[idx - 1] - target) / d } else { 0.0 };
                    tr[idx - 1] + t * (tr[idx] - tr[idx - 1])
                }
                _ => f64::NAN,
            }
        } else {
            f64::NAN
        };
        if !self.has_matter_read() {
            return vec![n_tf, edge, rh];
        }
        let nc = self.nc;
        let ncol = self.ncol.max(1);
        let stride = self.stride();
        let (cx, cy, cz) = (self.w as f64 / 2.0 - 0.5, self.h as f64 / 2.0 - 0.5, self.d as f64 / 2.0 - 0.5);
        let rmax = *tr.last().unwrap_or(&0.0);
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let (dx, dy, dz) = (x as f64 - cx, y as f64 - cy, if self.dim == 3 { z as f64 - cz } else { 0.0 });
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let rho = if tr.len() < 2 || r >= rmax {
                0.0
            } else {
                let j = tr.partition_point(|&v| v < r).max(1).min(tr.len() - 1);
                let d = tr[j] - tr[j - 1];
                let t = if d.abs() > 1e-30 { (r - tr[j - 1]) / d } else { 0.0 };
                (trho[j - 1] + t * (trho[j] - trho[j - 1])).max(0.0)
            };
            for k in 0..stride {
                self.buffer_read[i * stride + k] = 0.0;
            }
            if has_walls && self.wall[i] != 0 {
                continue;
            }
            let a = (rho / nc as f64).sqrt() as f32;
            for k in 0..nc {
                self.buffer_read[i * stride + 2 * (k * ncol)] = a;
            }
        }
        self.t = 0;
        self.theta_ref = 0.0;
        self.sol.reset();
        self.autocorr.active = false;
        self.autocorr.count = 0;
        self.autocorr.spec_count = 0;
        self.autocorr.bins = 0;
        self.autocorr.psi0.clear();
        self.modes.frames.clear();
        if self.grav.mode != 0 {
            self.poisson_solve(crate::gravity::PoissonSource::Matter, false);
            self.grav.phi_prev.clone_from(&self.grav.phi);
            self.update_phi_minmax();
        }
        if self.em.mode != 0 {
            if self.ncol > 1 {
                self.ym_store_gauss_ref();
            } else if self.higgs.mode > 0 {
                self.higgs_store_gauss_ref();
            } else if self.em.mode == 2 {
                self.em_init_gauss();
            }
        }
        vec![n_tf, edge, rh]
    }

    /// [R½, ρ₀] del núcleo centrado en la malla: ρ₀ media de las 8 celdas centrales y R½ el radio en
    /// que el promedio por capas esféricas (de ancho 1) baja a ρ₀/2.
    pub fn core_half_radius(&self) -> Vec<f64> {
        let (cx, cy, cz) = (self.w as f64 / 2.0 - 0.5, self.h as f64 / 2.0 - 0.5, self.d as f64 / 2.0 - 0.5);
        let nb = self.w.max(self.h).max(self.d);
        let mut sum = vec![0.0f64; nb];
        let mut cnt = vec![0.0f64; nb];
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let (dx, dy, dz) = (x as f64 - cx, y as f64 - cy, if self.dim == 3 { z as f64 - cz } else { 0.0 });
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let b = r.floor() as usize;
            if b < nb {
                sum[b] += self.density(i) as f64;
                cnt[b] += 1.0;
            }
        }
        let mut first_nonempty: Option<(usize, f64)> = None;
        for b in 0..nb {
            if cnt[b] > 0.0 {
                first_nonempty = Some((b, sum[b] / cnt[b]));
                break;
            }
        }
        let Some((mut prev_b, rho0)) = first_nonempty else {
            return vec![f64::NAN, 0.0];
        };
        if !rho0.is_finite() || rho0 <= 0.0 {
            return vec![f64::NAN, rho0];
        }
        let mut prev_val = rho0;
        let mut rh = f64::NAN;
        for b in (prev_b + 1)..nb {
            if cnt[b] <= 0.0 {
                continue;
            }
            let cur_val = sum[b] / cnt[b];
            if !cur_val.is_finite() {
                return vec![f64::NAN, rho0];
            }
            if cur_val <= 0.5 * rho0 {
                let (r0, r1) = (prev_b as f64 + 0.5, b as f64 + 0.5);
                let d = prev_val - cur_val;
                let t = if d.abs() > 1e-30 { (prev_val - 0.5 * rho0) / d } else { 0.0 };
                rh = r0 + t * (r1 - r0);
                break;
            }
            prev_b = b;
            prev_val = cur_val;
        }
        vec![rh, rho0]
    }
}
