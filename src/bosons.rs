//! Producción clásica de bosones (§2.24 y §3.22). Los bosones del modelo estándar ya son campos
//! clásicos en esta app (§2.11 y §2.12); con ocupaciones grandes, su producción por resonancias o
//! inestabilidades es física clásica legítima (la aproximación clásico-estadística del
//! recalentamiento, con una semilla de ħ_ef/2 por modo).
//! - W y Z desde un Higgs homogéneo que oscila (resonancia paramétrica): la energía eléctrica por
//!   capa k̂² de W±, Z y fotón, y el exponente de Floquet de la ecuación lineal de cada capa con el
//!   φ(t) de la red, integrada con el mismo salto de rana.
//! - Higgs desde un condensado de W¹ uniforme (resonancia en ω_k = M_W).
//! - Gluones cargados desde un campo de color uniforme (Nielsen–Olesen) y W desde un campo
//!   electromagnético uniforme (Ambjørn–Olesen), con el flujo cuantizado B·L² = 4πm.
//!
//! Convenios de la red: Ẽ^c = g·E^c (SU(2)) y E_B físico (U(1)_Y, la carga del Higgs es g′/2). La
//! componente neutra del Higgs ve la fase −(θ³ + g′·A)/2, así que el Z es (g·W³ + g′·B)/√(g² + g′²)
//! y el fotón (g′·W³ − g·B)/√(g² + g′²). Como el enlace de SU(2) avanza con θ̇ = +Ẽ y el de U(1)
//! con Ȧ = −E, en campos eléctricos E_Z = (Ẽ³ − g′·E_B)/√(g² + g′²) y E_γ = (g′·Ẽ³/g + g·E_B)/√(g² + g′²):
//! un fotón puro tiene E_B = Ẽ³/g′ y un Z puro, E_B = −g′·Ẽ³/g² (§3.22).

use crate::rng::SplitMix64;
use crate::sun::Algebra;
use crate::util::clamp_finite;
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

const MAX_BOS_RECORD: usize = 100_000;

pub struct Bosons {
    /// δ₀ de la última `set_higgs_oscillation` (para el φ(t) de Floquet).
    pub delta0: f64,
    pub shell: Vec<f64>,
    /// Registro del condensado de W: cos(θ/2) y |Φ| medios antes de cada subpaso, y la amplitud del
    /// modo radial tras cada paso.
    pub record: bool,
    pub rec_chalf: Vec<f64>,
    pub rec_phi: Vec<f64>,
    pub rec_amp: Vec<f64>,
    pub wc_k: usize,
    pub wc_seed: f64,
    pub rec_substeps: u32,
    pub rec_kappa: f64,
    pub rec_v: f64,
    pub rec_lambda: f64,
}

impl Bosons {
    pub fn new() -> Self {
        Bosons {
            delta0: 0.0,
            shell: Vec::new(),
            record: false,
            rec_chalf: Vec::new(),
            rec_phi: Vec::new(),
            rec_amp: Vec::new(),
            wc_k: 1,
            wc_seed: 0.0,
            rec_substeps: 1,
            rec_kappa: 0.25,
            rec_v: 1.0,
            rec_lambda: 0.0,
        }
    }
}

/// Tasa de la envolvente: ajuste lineal de ln|y| en los máximos locales de |y| dentro de [t0, t1).
pub fn envelope_rate(ys: &[f64], t0: usize, t1: usize) -> f64 {
    let t1 = t1.min(ys.len().saturating_sub(1));
    let (mut xs, mut ls) = (Vec::new(), Vec::new());
    for t in t0.max(1)..t1 {
        let (a, b, c) = (ys[t - 1].abs(), ys[t].abs(), ys[t + 1].abs());
        if b >= a && b > c && b > 0.0 {
            xs.push(t as f64);
            ls.push(b.ln());
        }
    }
    if xs.len() < 2 {
        return f64::NAN;
    }
    crate::util::fit_linear(&xs, &ls).1
}

impl QuantumSpacetimeUniverse {
    fn bos_require_ew(&mut self) -> bool {
        if self.higgs.mode != 2 || self.sm.active {
            self.set_message("Hace falta el escenario electrodébil de Higgs sin el modelo estándar activo (set_higgs con modo 2).");
            return false;
        }
        true
    }

    /// Vacío limpio del doblete: Φ = (0, φ0), Π = 0, enlaces 1 y campos eléctricos y A a cero.
    fn bos_reset_ew(&mut self, phi0: f64) {
        let n = self.n;
        for i in 0..n {
            self.higgs.phi[4 * i..4 * i + 4].copy_from_slice(&[0.0, 0.0, phi0, 0.0]);
            self.higgs.pi[4 * i..4 * i + 4].copy_from_slice(&[0.0; 4]);
        }
        let id = Algebra::new(2).exp_minus_i(&[0.0; 3]);
        for l in 0..self.dim * n {
            self.ym.set_link(l, &id);
        }
        self.ym.e.iter_mut().for_each(|v| *v = 0.0);
        self.em.e.iter_mut().for_each(|v| *v = 0.0);
        self.em.a.iter_mut().for_each(|v| *v = 0.0);
        self.em.compact = false;
        self.em.invalidate_phases();
        self.bos.record = false;
        self.t = 0;
    }

    /// Hace transversos (div = 0, con U = 1) Ẽ^c y E: resta el gradiente que resuelve la ley de Gauss.
    fn bos_transverse(&mut self) {
        let n = self.n;
        let dim = self.dim;
        let div = |f: &dyn Fn(usize) -> f64, i: usize, u: &QuantumSpacetimeUniverse| -> f64 {
            let mut d = 0.0;
            for a in 0..dim {
                d += f(a * n + i) - f(a * n + u.nb(i, a, -1));
            }
            d
        };
        let (Some(mut src3), Some(mut src)) = (
            crate::util::try_alloc_vec(3 * n, 0.0f64),
            crate::util::try_alloc_vec(n, 0.0f64),
        ) else {
            self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
            return;
        };
        for c in 0..3 {
            for i in 0..n {
                let e = &self.ym.e;
                src3[3 * i + c] = -div(&|l| e[3 * l + c], i, self);
            }
        }
        self.ym_add_gradient(&src3);
        for (i, slot) in src.iter_mut().enumerate().take(n) {
            let e = &self.em.e;
            *slot = -div(&|l| e[l], i, self);
        }
        self.em_add_gradient_field(&src);
    }

    /// Ángulo de un campo uniforme a lo largo de T³ en el plano xy con B·L_x·L_y = 4π·m: A_y = B·x y,
    /// en la costura, A_x(L_x − 1, y) = −B·L_x·y. Calculado por sitio sin reservar vectores O(N).
    #[inline]
    fn bos_uniform_angle_at(&self, i: usize, b: f64) -> (f64, f64) {
        let (x, y, _) = self.coords(i);
        let ax = if x == self.w - 1 { -b * self.w as f64 * y as f64 } else { 0.0 };
        let ay = b * x as f64;
        (ax, ay)
    }

    /// Rotaciones aleatorias exp(−i·amp·n·T) de todos los enlaces SU(N), con Ẽ = 0 (Gauss exacta).
    fn bos_seed_links(&mut self, amp: f64, seed: u64) {
        let ng = self.ym.ng.min(8);
        let alg = Algebra::new(self.ym.n);
        let mut rng = SplitMix64::new(seed ^ 0xB05);
        let mut th = [0.0f64; 8];
        for l in 0..self.dim * self.n {
            for slot in th.iter_mut().take(ng) {
                *slot = amp * rng.gauss();
            }
            let u = self.ym.link(l).mul(&alg.exp_minus_i(&th[..ng]));
            self.ym.set_link(l, &u);
        }
    }

    /// Antes de cada subpaso del Higgs: cos(θ/2) medio de los enlaces z y |Φ| medio.
    pub(crate) fn bos_record_substep(&mut self) {
        if self.higgs.mode != 2
            || self.dim != 3
            || self.ym.n != 2
            || self.ym.ng < 3
            || self.higgs.phi.len() < 4 * self.n
            || self.n == 0
            || self.bos.rec_chalf.len() >= MAX_BOS_RECORD
        {
            return;
        }
        let n = self.n;
        let mut ch = 0.0;
        for i in 0..n {
            let u = self.ym.link(2 * n + i);
            ch += 0.5 * (u.get(0, 0) + u.get(1, 1)).re;
        }
        let mut ph = 0.0;
        for i in 0..n {
            ph += self.higgs.phi[4 * i..4 * i + 4].iter().map(|v| v * v).sum::<f64>().sqrt();
        }
        self.bos.rec_chalf.push(ch / n as f64);
        self.bos.rec_phi.push(ph / n as f64);
    }

    /// Tras cada paso: amplitud del modo radial (|Φ| − media) con k = k_index·2π/N_x a lo largo de x.
    pub(crate) fn bos_record_step(&mut self) {
        if self.higgs.mode != 2
            || self.higgs.phi.len() < 4 * self.n
            || self.n == 0
            || self.bos.rec_amp.len() >= MAX_BOS_RECORD
        {
            return;
        }
        let a = self.bos_radial_amplitude(self.bos.wc_k);
        self.bos.rec_amp.push(a);
    }

    pub(crate) fn bos_radial_amplitude(&self, k_index: usize) -> f64 {
        let n = self.n;
        let w = self.w;
        if n == 0 || w == 0 {
            return 0.0;
        }
        let k = 2.0 * PI * k_index as f64 / w as f64;
        let mut sc_stack = [(0.0f64, 0.0f64); 1024];
        let sc_heap: Vec<(f64, f64)>;
        let sc: &[(f64, f64)] = if w <= sc_stack.len() {
            for (x, dst) in sc_stack[..w].iter_mut().enumerate() {
                *dst = (k * x as f64).sin_cos();
            }
            &sc_stack[..w]
        } else {
            sc_heap = (0..w).map(|x| (k * x as f64).sin_cos()).collect();
            &sc_heap
        };
        let (mut sum_r, mut sum_cos, mut sum_sin, mut c_raw, mut s_raw) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut x = 0usize;
        for phi_chunk in self.higgs.phi.as_chunks::<4>().0.iter().take(n) {
            let r = (phi_chunk[0] * phi_chunk[0]
                + phi_chunk[1] * phi_chunk[1]
                + phi_chunk[2] * phi_chunk[2]
                + phi_chunk[3] * phi_chunk[3])
                .sqrt();
            let (sn, cs) = sc[x];
            x += 1;
            if x == w {
                x = 0;
            }
            sum_r += r;
            sum_cos += cs;
            sum_sin += sn;
            c_raw += r * cs;
            s_raw += r * sn;
        }
        let mean = sum_r / n as f64;
        let c = c_raw - mean * sum_cos;
        let s = s_raw - mean * sum_sin;
        let k_mod = k_index % w;
        let scale = if k_mod == 0 || (w.is_multiple_of(2) && 2 * k_mod == w) { 1.0 } else { 2.0 };
        scale * c.hypot(s) / n as f64
    }

    /// Campo eléctrico físico de una especie en el enlace l (0 = W¹, 1 = Z, 2 = fotón, 3 = W³).
    fn bos_species_e(&self, l: usize, species: u32) -> f64 {
        let (g, gp) = (self.higgs.g, self.higgs.gp);
        let nrm = (g * g + gp * gp).sqrt();
        if !g.is_finite() || !gp.is_finite() || g.abs() <= 1e-12 || nrm <= 1e-12 {
            return 0.0;
        }
        let e3 = self.ym.e[3 * l + 2];
        match species {
            0 => self.ym.e[3 * l] / g,
            1 => (e3 - gp * self.em.e[l]) / nrm,
            2 => (gp * e3 / g + g * self.em.e[l]) / nrm,
            _ => e3 / g,
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.24, escenario electrodébil: Φ = (0, v + δ₀) uniforme, Π = 0, enlaces 1 y una semilla
    /// transversa de varianza ħ_ef/2 por enlace en los campos eléctricos físicos (Ẽ^c = g·E^c y E_B),
    /// proyectada para que la ley de Gauss se cumpla exactamente.
    pub fn set_higgs_oscillation(&mut self, delta0: f32, hbar_eff: f32, seed: u64) {
        if !self.bos_require_ew() {
            return;
        }
        let d0 = clamp_finite(delta0 as f64, -10.0, 10.0, 0.0);
        let hb = clamp_finite(hbar_eff as f64, 0.0, 10.0, 0.0);
        let v = self.higgs.v;
        self.bos_reset_ew(v + d0);
        let sig = (0.5 * hb).sqrt();
        let g = self.higgs.g;
        let mut rng = SplitMix64::new(seed ^ 0x5EED);
        for x in self.ym.e.iter_mut() {
            *x = g * sig * rng.gauss();
        }
        for x in self.em.e.iter_mut() {
            *x = sig * rng.gauss();
        }
        self.bos_transverse();
        self.bos.delta0 = d0;
        self.higgs_store_gauss_ref();
    }

    /// Energía eléctrica por capa k̂² = Σ_a 4·sen²(k_a/2) de W± (Ẽ¹, Ẽ²), Z y fotón (FFT de Ẽ y
    /// E_B): [número de capas, y por capa k̂², P_W, P_Z, P_γ].
    pub fn gauge_shell_power_ptr(&mut self) -> *const f64 {
        if self.higgs.mode != 2
            || self.ym.ng != 3
            || self.ym.e.len() < 3 * self.dim * self.n
            || self.em.e.len() < self.dim * self.n
            || self.higgs.g.abs() <= 1e-12
            || self.n == 0
        {
            self.bos.shell = vec![0.0];
            return crate::util::slice_ptr_or_null(&self.bos.shell);
        }
        let (w, h, d, n, dim) = (self.w, self.h, self.d, self.n, self.dim);
        let Some(mut fft) = self.take_fft() else {
            self.bos.shell = vec![0.0];
            return crate::util::slice_ptr_or_null(&self.bos.shell);
        };
        let mut acc: BTreeMap<i64, [f64; 4]> = BTreeMap::new();
        let (Some(mut khat2), Some(mut buf)) = (
            crate::util::try_alloc_vec(n, 0.0f64),
            crate::util::try_alloc_vec(n, Complex::new(0.0, 0.0)),
        ) else {
            self.fft = Some(fft);
            self.bos.shell = vec![0.0];
            return crate::util::slice_ptr_or_null(&self.bos.shell);
        };
        for (i, slot) in khat2.iter_mut().enumerate() {
            let (x, y, z) = self.coords(i);
            let s = |m: usize, l: usize| 4.0 * (PI * m as f64 / l as f64).sin().powi(2);
            *slot = s(x, w) + s(y, h) + if dim == 3 { s(z, d) } else { 0.0 };
        }
        for (col, species) in [(1usize, 0u32), (1, 4), (2, 1), (3, 2)] {
            for a in 0..dim {
                for (i, slot) in buf.iter_mut().enumerate() {
                    let l = a * n + i;
                    let v = if species == 4 { self.ym.e[3 * l + 1] / self.higgs.g } else { self.bos_species_e(l, species) };
                    *slot = Complex::new(v, 0.0);
                }
                fft.forward(&mut buf);
                for (b, &kh) in buf.iter().zip(&khat2) {
                    let key = (kh * 1e8).round() as i64;
                    let e = acc.entry(key).or_insert([kh, 0.0, 0.0, 0.0]);
                    e[col] += 0.5 * b.norm_sqr() / n as f64;
                }
            }
        }
        self.fft = Some(fft);
        let mut out = vec![acc.len() as f64];
        for (_, v) in acc {
            out.extend_from_slice(&v);
        }
        self.bos.shell = out;
        crate::util::slice_ptr_or_null(&self.bos.shell)
    }

    /// Longitud en `f64` del resultado de `gauge_shell_power_ptr`.
    pub fn gauge_shell_power_len(&self) -> u32 {
        self.bos.shell.len() as u32
    }

    /// Reparto de la energía: [total, Higgs (|Π|² + κ|DΦ|² + V), eléctrica de W±, de Z y de fotón].
    pub fn gauge_energy_split(&mut self) -> Vec<f64> {
        if self.higgs.mode != 2
            || self.ym.ng != 3
            || self.ym.e.len() < 3 * self.dim * self.n
            || self.em.e.len() < self.dim * self.n
            || self.higgs.phi.len() < 4 * self.n
            || self.higgs.g.abs() <= 1e-12
        {
            return vec![0.0; 5];
        }
        let total = self.higgs_compute_energy_density();
        let (n, dim) = (self.n, self.dim);
        let (v2, lam, c2) = (self.higgs.v * self.higgs.v, self.higgs.lambda, self.em.kappa);
        let mut eh = 0.0;
        for i in 0..n {
            let p2: f64 = self.higgs.pi[4 * i..4 * i + 4].iter().map(|v| v * v).sum();
            let f2: f64 = self.higgs.phi[4 * i..4 * i + 4].iter().map(|v| v * v).sum();
            let mut grad = 0.0;
            for a in 0..dim {
                grad += self.higgs_grad2(i, a);
            }
            eh += p2 + c2 * grad + lam * (f2 - v2).powi(2);
        }
        let mut es = [0.0f64; 3];
        for l in 0..dim * n {
            let w1 = self.ym.e[3 * l] / self.higgs.g;
            let w2 = self.ym.e[3 * l + 1] / self.higgs.g;
            es[0] += 0.5 * (w1 * w1 + w2 * w2);
            es[1] += 0.5 * self.bos_species_e(l, 1).powi(2);
            es[2] += 0.5 * self.bos_species_e(l, 2).powi(2);
        }
        vec![total, eh, es[0], es[1], es[2]]
    }

    /// §2.24: exponente de Floquet de la capa k̂² (0 = W, 1 = Z, 2 = fotón) con el φ(t) homogéneo de
    /// la red (Φ = (0, v + δ₀) en reposo), integrado con el mismo salto de rana de s subpasos sobre un
    /// número entero de períodos (el que mejor cae en pasos enteros entre 15 y 60).
    pub fn floquet_exponent(&self, khat2: f32, species: u32) -> f64 {
        let khat2_f = khat2 as f64;
        if !khat2_f.is_finite() || khat2_f < 0.0 || khat2_f > 4.0 * self.dim as f64 + 1e-5 {
            return f64::NAN;
        }
        let s = self.em.substeps.max(1) as usize;
        let dt = 1.0 / s as f64;
        let (kap, g, gp, v, lam) = (self.em.kappa, self.higgs.g, self.higgs.gp, self.higgs.v, self.higgs.lambda);
        if !self.bos.delta0.is_finite()
            || self.bos.delta0.abs() < 1e-12
            || !lam.is_finite()
            || lam <= 0.0
        {
            return 0.0;
        }
        let m2 = |phi: f64| -> f64 {
            match species {
                0 => kap * g * g * phi * phi / 2.0,
                1 => kap * (g * g + gp * gp) * phi * phi / 2.0,
                _ => 0.0,
            }
        };
        let phi0 = v + self.bos.delta0;
        // período de φ(t): máximos (π cambia de + a −)
        let (mut phi, mut pi) = (phi0, 0.0f64);
        let mut maxima: Vec<f64> = Vec::new();
        let mut t = 0.0;
        let mut iters = 0usize;
        let mut diverged = false;
        while maxima.len() < 12 && t < 1e5 && iters < 500_000 {
            if !phi.is_finite() || !pi.is_finite() {
                diverged = true;
                break;
            }
            if pi == 0.0 && (phi * phi - v * v).abs() * phi.abs() < 1e-15 {
                break;
            }
            iters += 1;
            let pold = pi;
            pi += dt * (-2.0 * lam * (phi * phi - v * v) * phi);
            phi += dt * pi;
            t += dt;
            if !phi.is_finite() || !pi.is_finite() {
                diverged = true;
                break;
            }
            if pold > 0.0 && pi <= 0.0 {
                maxima.push(t - dt * pi / (pi - pold));
            }
        }
        if diverged {
            return f64::NAN;
        }
        if maxima.len() < 3 {
            return 0.0;
        }
        let period = (maxima[maxima.len() - 1] - maxima[0]) / (maxima.len() - 1) as f64;
        let mut best = (f64::INFINITY, 20usize);
        for np in 15..=60 {
            let x = np as f64 * period;
            let err = (x - x.round()).abs();
            if err < best.0 {
                best = (err, np);
            }
        }
        let max_nsteps = (500_000 / s).max(1);
        let nsteps = ((best.1 as f64 * period).round() as usize).clamp(1, max_nsteps);
        // monodromía de (W, E): E ← E − dt·(κk̂² + M²(φ))·W, W ← W + dt·E, con φ en el mismo salto de rana.
        // Evolucionamos ambas columnas simultáneamente y reescalamos cuando la norma supere 1e100 para evitar
        // desbordamiento de f64 en resonancias fuertes (donde antes devolvía falsamente 0.0).
        let (mut phi, mut pi) = (phi0, 0.0f64);
        let (mut w0, mut e0) = (1.0f64, 0.0f64);
        let (mut w1, mut e1) = (0.0f64, 1.0f64);
        let mut log_scale = 0.0f64;
        for _ in 0..nsteps * s {
            let om2 = kap * khat2 as f64 + m2(phi);
            pi += dt * (-2.0 * lam * (phi * phi - v * v) * phi);
            e0 -= dt * om2 * w0;
            e1 -= dt * om2 * w1;
            phi += dt * pi;
            w0 += dt * e0;
            w1 += dt * e1;
            if !(phi.is_finite()
                && pi.is_finite()
                && w0.is_finite()
                && e0.is_finite()
                && w1.is_finite()
                && e1.is_finite())
            {
                return f64::NAN;
            }
            let mx = w0.abs().max(e0.abs()).max(w1.abs()).max(e1.abs());
            if mx > 1.0e100 {
                let inv = 1.0 / mx;
                w0 *= inv;
                e0 *= inv;
                w1 *= inv;
                e1 *= inv;
                log_scale += mx.ln();
            }
        }
        let half_tr = 0.5 * (w0 + e1).abs();
        let det = w0 * e1 - w1 * e0;
        if !half_tr.is_finite() || !det.is_finite() {
            return f64::NAN;
        }
        let disc = half_tr * half_tr - det;
        let ln_rho = if disc > 0.0 {
            let rho_scaled = half_tr + disc.sqrt();
            if rho_scaled > 0.0 && rho_scaled.is_finite() {
                (log_scale + rho_scaled.ln()).max(0.0)
            } else {
                0.0
            }
        } else {
            let det_abs = det.abs();
            if det_abs > 0.0 {
                (log_scale + 0.5 * det_abs.ln()).max(0.0)
            } else {
                0.0
            }
        };
        ln_rho / nsteps as f64
    }
}

impl QuantumSpacetimeUniverse {
    /// Siembra un solo modo de gauge transverso en los enlaces y, con k = k_index·2π/N_x a lo largo
    /// de x: 0 = W¹, 1 = Z puro, 2 = fotón puro, 3 = W³ solo; `amplitude` es la del campo eléctrico
    /// físico. Gauss sigue exacta (div = 0).
    pub fn seed_gauge_mode(&mut self, species: u32, k_index: u32, amplitude: f32) {
        if !self.bos_require_ew() {
            return;
        }
        if self.dim < 2 || self.ym.ng != 3 || self.ym.e.len() < 3 * 2 * self.n || self.em.e.len() < 2 * self.n {
            return;
        }
        let amp = clamp_finite(amplitude as f64, -1e6, 1e6, 0.0);
        let n = self.n;
        let (g, gp) = (self.higgs.g, self.higgs.gp);
        let nrm = (g * g + gp * gp).sqrt();
        if nrm <= 1e-12 {
            return;
        }
        let k = 2.0 * PI * k_index as f64 / self.w as f64;
        for i in 0..n {
            let (x, _, _) = self.coords(i);
            let f = amp * (k * x as f64).cos();
            let l = n + i;
            match species {
                0 => self.ym.e[3 * l] += g * f,
                1 => {
                    self.ym.e[3 * l + 2] += g * g * f / nrm;
                    self.em.e[l] -= gp * f / nrm;
                }
                2 => {
                    self.ym.e[3 * l + 2] += g * gp * f / nrm;
                    self.em.e[l] += g * f / nrm;
                }
                _ => self.ym.e[3 * l + 2] += g * f,
            }
        }
        self.higgs_store_gauss_ref();
    }

    /// Amplitud de Fourier (k = k_index·2π/N_x a lo largo de x) del campo eléctrico físico de una
    /// especie en los enlaces y.
    pub fn gauge_mode_amplitude(&self, species: u32, k_index: u32) -> f64 {
        if self.higgs.mode != 2
            || self.dim < 2
            || self.ym.ng != 3
            || self.ym.e.len() < 3 * 2 * self.n
            || self.em.e.len() < 2 * self.n
            || self.n == 0
            || self.w == 0
        {
            return 0.0;
        }
        let n = self.n;
        let w = self.w;
        let mut marg = vec![0.0f64; w];
        for i in 0..n {
            let x = i % w;
            marg[x] += self.bos_species_e(n + i, species);
        }
        let k = 2.0 * PI * k_index as f64 / w as f64;
        let (mut c, mut s) = (0.0, 0.0);
        for (x, &ex) in marg.iter().enumerate() {
            let (sn, cs) = (k * x as f64).sin_cos();
            c += ex * cs;
            s += ex * sn;
        }
        // Factor 1 para los modos reales no duplicados (DC k ≡ 0 y Nyquist 2k ≡ W con W par);
        // factor 2 para pares conjugados (k, W − k).
        let k_mod = (k_index as usize) % w;
        let scale = if k_mod == 0 || (w.is_multiple_of(2) && 2 * k_mod == w) {
            1.0
        } else {
            2.0
        };
        scale * c.hypot(s) / n as f64
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {

    /// §2.24: el vacío Φ = (0, v) con un W¹ uniforme en los enlaces z (U_z = exp(−iθ₀T¹), Ẽ = 0) y un
    /// modo radial del Higgs con k = higgs_mode_k·2π/N_x a lo largo de x y amplitud `seed`. Empieza a
    /// registrar θ(t), φ(t) y la amplitud del modo para la predicción lineal.
    pub fn set_w_condensate(&mut self, theta0: f32, higgs_mode_k: u32, seed: f32) {
        if !self.bos_require_ew() {
            return;
        }
        if self.dim != 3 {
            self.set_message("El condensado de W requiere una malla 3D.");
            return;
        }
        let th0 = clamp_finite(theta0 as f64, -100.0, 100.0, 0.0);
        let sd = clamp_finite(seed as f64, -10.0, 10.0, 0.0);
        let v = self.higgs.v;
        self.bos_reset_ew(v);
        let n = self.n;
        let u = Algebra::new(2).exp_minus_i(&[th0, 0.0, 0.0]);
        for i in 0..n {
            self.ym.set_link(2 * n + i, &u);
        }
        let k = 2.0 * PI * higgs_mode_k as f64 / self.w as f64;
        for i in 0..n {
            let (x, _, _) = self.coords(i);
            self.higgs.phi[4 * i + 2] = v + sd * (k * x as f64).cos();
        }
        self.higgs_store_gauss_ref();
        self.bos.wc_k = higgs_mode_k as usize;
        self.bos.wc_seed = sd;
        self.bos.rec_substeps = self.em.substeps.max(1);
        self.bos.rec_kappa = self.em.kappa;
        self.bos.rec_v = self.higgs.v;
        self.bos.rec_lambda = self.higgs.lambda;
        self.bos.rec_chalf.clear();
        self.bos.rec_phi.clear();
        self.bos.rec_amp = vec![self.bos_radial_amplitude(higgs_mode_k as usize)];
        self.bos.record = true;
    }

    /// Serie registrada del condensado de W: [pasos, amplitud del modo en la red (pasos + 1 valores),
    /// la de la integración lineal con la serie θ(t), φ(t) de la red (pasos + 1), cos(θ/2) por paso].
    /// La ecuación lineal es ḧ = −[κk̂² + 2λ(3φ² − v²) + 2κ(1 − cos(θ/2))]·h, con el mismo salto de rana.
    pub fn w_condensate_series(&self) -> Vec<f64> {
        if self.bos.rec_amp.is_empty() || self.w == 0 {
            return vec![0.0];
        }
        let s = self.bos.rec_substeps.max(1) as usize;
        let dt = 1.0 / s as f64;
        let steps = self.bos.rec_amp.len().saturating_sub(1);
        let (kap, v, lam) = (self.bos.rec_kappa, self.bos.rec_v, self.bos.rec_lambda);
        let k = 2.0 * PI * self.bos.wc_k as f64 / self.w as f64;
        let kh2 = 4.0 * (0.5 * k).sin().powi(2);
        let (mut h, mut p) = (self.bos.wc_seed, 0.0f64);
        let mut lin = vec![h.abs()];
        let mut ch = Vec::with_capacity(steps);
        for t in 0..steps {
            for j in 0..s {
                let idx = t * s + j;
                if idx >= self.bos.rec_phi.len() || idx >= self.bos.rec_chalf.len() {
                    break;
                }
                let (c, f) = (self.bos.rec_chalf[idx], self.bos.rec_phi[idx]);
                let om2 = kap * kh2 + 2.0 * lam * (3.0 * f * f - v * v) + 2.0 * kap * (1.0 - c);
                p -= dt * om2 * h;
                h += dt * p;
            }
            lin.push(h.abs());
            ch.push(self.bos.rec_chalf.get(t * s).copied().unwrap_or(1.0));
        }
        let mut out = vec![steps as f64];
        out.extend_from_slice(&self.bos.rec_amp);
        out.extend_from_slice(&lin);
        out.extend_from_slice(&ch);
        out
    }

    /// Tasas de la envolvente entre los pasos t0 y t1: [en la red, en la integración lineal].
    pub fn w_condensate_rates(&self, t0: u32, t1: u32) -> Vec<f64> {
        let s = self.w_condensate_series();
        if s.is_empty() || !s[0].is_finite() || s[0] < 0.0 {
            return vec![f64::NAN, f64::NAN];
        }
        let steps = s[0] as usize;
        let need = 2usize.saturating_mul(steps).saturating_add(3);
        if s.len() < need {
            return vec![f64::NAN, f64::NAN];
        }
        let lat = &s[1..steps + 2];
        let lin = &s[steps + 2..2 * steps + 3];
        vec![envelope_rate(lat, t0 as usize, t1 as usize), envelope_rate(lin, t0 as usize, t1 as usize)]
    }

    /// Deja de registrar el condensado de W.
    pub fn stop_w_condensate_record(&mut self) {
        self.bos.record = false;
    }

    /// §2.24: SU(N) puro (escenario materia, sin materia), B uniforme a lo largo de T³ en el plano xy
    /// (B·L_x·L_y = 4π·m, costura retorcida) y rotaciones aleatorias de los enlaces de amplitud
    /// `seed_amplitude` con Ẽ = 0 (la ley de Gauss se cumple exactamente).
    pub fn set_uniform_colour_b(&mut self, flux_quanta: u32, seed_amplitude: f32) {
        self.message.clear();
        if self.scenario != 0 || self.dim != 3 {
            self.set_message("El campo de color uniforme es del escenario materia en 3D (SU(N) puro).");
            return;
        }
        if self.ncol < 2 && !self.resize_colour(2) {
            return;
        }
        self.higgs = crate::higgs::HiggsField::new();
        self.bos.record = false;
        self.fl = crate::flavour::Flavour::new();
        self.e_cap = 0.0;
        self.sync_engine();
        self.clear();
        self.em.mode = 2;
        self.em.substeps = self.em.substeps.max(2);
        let b = 4.0 * PI * flux_quanta as f64 / (self.w * self.h) as f64;
        let n = self.n;
        let alg = Algebra::new(self.ym.n);
        let mut th = vec![0.0; self.ym.ng];
        for i in 0..n {
            let (ax, ay) = self.bos_uniform_angle_at(i, b);
            th[2] = ax;
            self.ym.set_link(i, &alg.exp_minus_i(&th));
            th[2] = ay;
            self.ym.set_link(n + i, &alg.exp_minus_i(&th));
            th[2] = 0.0;
            self.ym.set_link(2 * n + i, &alg.exp_minus_i(&th));
        }
        self.ym.e.iter_mut().for_each(|v| *v = 0.0);
        let amp = clamp_finite(seed_amplitude as f64, 0.0, 10.0, 0.0);
        self.bos_seed_links(amp, 0x6C00);
        self.ym_store_gauss_ref();
        self.t = 0;
    }

    /// Energía eléctrica ½Σ(Ẽ^c)² de las componentes cargadas respecto a T³ (SU(2): 1 y 2; SU(3):
    /// 1, 2, 4, 5, 6 y 7), en unidades de la red.
    pub fn charged_gluon_energy(&self) -> f64 {
        let ng = self.ym.ng;
        if self.ncol < 2 || (ng != 3 && ng != 8) || self.ym.e.len() < self.dim * self.n * ng {
            return 0.0;
        }
        let charged: &[usize] = if ng == 3 { &[0, 1] } else { &[0, 1, 3, 4, 5, 6] };
        let mut e = 0.0;
        for l in 0..self.dim * self.n {
            for &c in charged {
                e += 0.5 * self.ym.e[l * ng + c].powi(2);
            }
        }
        e
    }

    /// §2.24: escenario electrodébil en el vacío Φ = (0, v) con un campo electromagnético uniforme
    /// (ángulo θ en T³ y A_Y = −θ/g′, que la componente neutra del Higgs no ve), con B·L_x·L_y = 4π·m,
    /// la U(1)_Y compacta (c = g′/2) y rotaciones aleatorias de los enlaces SU(2) de amplitud
    /// `seed_amplitude`.
    pub fn set_uniform_em_b(&mut self, flux_quanta: u32, seed_amplitude: f32) {
        self.message.clear();
        if !self.bos_require_ew() {
            return;
        }
        if self.dim < 2 || !self.higgs.gp.is_finite() || self.higgs.gp.abs() <= 1e-12 {
            self.set_message("El campo EM uniforme requiere dim >= 2 y g' != 0.");
            return;
        }
        let amp = clamp_finite(seed_amplitude as f64, 0.0, 10.0, 0.0);
        let v = self.higgs.v;
        self.bos_reset_ew(v);
        if !self.ensure_em_full_buffers() {
            return;
        }
        self.em.compact = true;
        let b = 4.0 * PI * flux_quanta as f64 / (self.w * self.h) as f64;
        let n = self.n;
        let alg = Algebra::new(2);
        let gp = self.higgs.gp;
        for i in 0..n {
            let (ax, ay) = self.bos_uniform_angle_at(i, b);
            self.ym.set_link(i, &alg.exp_minus_i(&[0.0, 0.0, ax]));
            self.ym.set_link(n + i, &alg.exp_minus_i(&[0.0, 0.0, ay]));
            self.em.a[i] = -ax / gp;
            self.em.a[n + i] = -ay / gp;
        }
        self.em.invalidate_phases();
        self.bos_seed_links(amp, 0xA0B);
        self.higgs_store_gauss_ref();
    }

    /// Energía eléctrica de los W cargados, ½Σ(Ẽ¹² + Ẽ²²)/g².
    pub fn charged_w_energy(&self) -> f64 {
        if self.higgs.mode != 2
            || self.ym.ng != 3
            || self.ym.e.len() < 3 * self.dim * self.n
            || !self.higgs.g.is_finite()
            || self.higgs.g.abs() <= 1e-12
        {
            return 0.0;
        }
        let g2 = self.higgs.g * self.higgs.g;
        let mut e = 0.0;
        for l in 0..self.dim * self.n {
            e += 0.5 * (self.ym.e[3 * l].powi(2) + self.ym.e[3 * l + 1].powi(2)) / g2;
        }
        e
    }

    /// Máximo de |Φ₁|, la componente cargada del Higgs (el condensado de Ambjørn–Olesen).
    pub fn charged_higgs_max(&self) -> f64 {
        if self.higgs.mode != 2 || self.higgs.phi.len() < 4 * self.n {
            return 0.0;
        }
        (0..self.n)
            .map(|i| self.higgs.phi[4 * i].hypot(self.higgs.phi[4 * i + 1]))
            .fold(0.0, crate::util::max_propagating_nan)
    }

    /// Máximo de |Ẽ|, |E| y |Π|: con un fondo estático y sin semilla, la fuerza tras un paso.
    pub fn field_max_abs(&self) -> f64 {
        let m = |v: &[f64]| v.iter().fold(0.0f64, |a, x| crate::util::max_propagating_nan(a, x.abs()));
        let m1 = crate::util::max_propagating_nan(m(&self.ym.e), m(&self.em.e));
        crate::util::max_propagating_nan(m1, m(&self.higgs.pi))
    }
}
