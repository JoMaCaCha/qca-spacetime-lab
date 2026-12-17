//! Escenario luz (§2.19): un fermión sin masa de 2 componentes con una velocidad de la luz local,
//! para métricas estáticas y diagonales ds² = dt² − n(r)²·dx² (que no son conformemente planas) y
//! para métricas uniformes que dependen del tiempo.
//! - Pieza 1D: U = S_z(k)·exp(−iθσ_x); dos pasos cerca de k = π/2 dan un Dirac sin masa de velocidad
//!   cos θ con eje n_θ = (0, sin θ, cos θ).
//! - Ronda: W = [R_y·U_y²·R_y†]·[R_x·U_x²·R_x†], con R_x = cos(θ/2) − i·sin(θ/2)·σ_x (el eje pasa a
//!   σ_z), U_y con el desplazamiento en la base σ_x y moneda exp(−iθσ_z), y R_y = cos(θ/2) −
//!   i·sin(θ/2)·σ_z. Cerca de k = (π/2, π/2): un cono isótropo de velocidad cos θ/2 por paso.
//! - Con θ(r): c(r) = cos θ(r)/2 y n(r) = c₀/cos θ(r). Es la propagación de la luz en una métrica
//!   dada: no resuelve las ecuaciones de Einstein y no sirve para una partícula con masa (§3.17).

use crate::dirac2d::su2_band;
use crate::fftn::wavenumber;
use crate::spinor::cx;
use crate::sun::C;
use crate::util::{clamp_finite, min_image};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use wasm_bindgen::prelude::*;

pub struct Light {
    pub theta0: f64,
    /// θ por celda de cada media ronda (x e y) y sus funciones precalculadas.
    pub th: [Vec<f64>; 2],
    pub cs: [Vec<f64>; 2],
    pub sn: [Vec<f64>; 2],
    pub ch: [Vec<f64>; 2],
    pub sh: [Vec<f64>; 2],
    pub psi: Vec<C>,
    pub tmp: Vec<C>,
    pub gm: f64,
    pub src: [f64; 2],
    pub soft: f64,
    /// 0 = nada, 1 = expansión, 2 = onda gravitacional.
    pub metric_kind: u32,
    pub metric_amp: f64,
    pub metric_period: f64,
    pub rounds: u32,
    /// Caché incremental (t, a(t)) del integrador RK4 FLRW (`metric_kind` 3 y 4).
    pub flrw_t: f64,
    pub flrw_a: f64,
    /// Centroide sin envolver (seguido de ronda en ronda) y el último centroide circular.
    pub unwrapped: [f64; 2],
    pub last: [f64; 2],
    pub tracking: bool,
}

impl Light {
    pub fn new() -> Self {
        Light {
            theta0: 0.3,
            th: [Vec::new(), Vec::new()],
            cs: [Vec::new(), Vec::new()],
            sn: [Vec::new(), Vec::new()],
            ch: [Vec::new(), Vec::new()],
            sh: [Vec::new(), Vec::new()],
            psi: Vec::new(),
            tmp: Vec::new(),
            gm: 0.0,
            src: [0.0; 2],
            soft: 4.0,
            metric_kind: 0,
            metric_amp: 0.0,
            metric_period: 1.0,
            rounds: 0,
            flrw_t: 0.0,
            flrw_a: 1.0,
            unwrapped: [0.0; 2],
            last: [0.0; 2],
            tracking: false,
        }
    }

    fn set_theta(&mut self, half: usize, i: usize, th: f64) {
        self.th[half][i] = th;
        self.cs[half][i] = th.cos();
        self.sn[half][i] = th.sin();
        self.ch[half][i] = (0.5 * th).cos();
        self.sh[half][i] = (0.5 * th).sin();
    }

    pub(crate) fn flrw_reset(&mut self) {
        self.flrw_t = 0.0;
        self.flrw_a = 1.0;
    }

    fn flrw_integrate_a(&self, t_start: f64, a_start: f64, t_end: f64) -> f64 {
        let a_max = self.metric_amp.max(1.0);
        if t_end <= t_start || a_start >= a_max {
            return a_start.min(a_max);
        }
        let model = if self.metric_kind == 4 {
            crate::flrw::FlrwModel::lee2026_qcd_de()
        } else {
            crate::flrw::FlrwModel::desi_lcdm()
        };
        let z_init = 2.0f64;
        let e_init = model.e_of_z(z_init).max(1e-12);
        let h_init = (2.0 / 3.0) / self.metric_period.max(1e-9);
        let rhs = |av: f64| -> f64 {
            let z = ((1.0 + z_init) / av.max(1e-6) - 1.0).max(-0.999);
            h_init * av * (model.e_of_z(z) / e_init)
        };
        // Paso máximo acotado por estabilidad RK4 (H·dt <= 0.05 << 2.78) sin tope fijo en `steps`:
        // como H(a) >= 0.25·h_init en los modelos ΛCDM/QCD-DE, `cur` alcanza `a_max` en ≤ ~2000 pasos.
        let dt_max = (0.05 / h_init.max(1e-9)).clamp(1e-6, 2.0);
        let span = t_end - t_start;
        let steps_f = (span / dt_max).ceil();
        let steps = if steps_f.is_finite() {
            (steps_f as usize).clamp(1, 100_000)
        } else {
            100_000
        };
        let dt = span / steps as f64;
        let mut cur = a_start.max(1.0);
        for _ in 0..steps {
            let k1 = rhs(cur);
            let k2 = rhs(cur + 0.5 * dt * k1);
            let k3 = rhs(cur + 0.5 * dt * k2);
            let k4 = rhs(cur + dt * k3);
            cur += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            if !cur.is_finite() || cur >= a_max {
                return a_max;
            }
        }
        cur.min(a_max)
    }

    /// Avanza incrementalmente la caché RK4 FLRW hasta `t` y devuelve `(θ_x, θ_y)`.
    pub(crate) fn advance_metric_thetas(&mut self, t: f64) -> (f64, f64) {
        if matches!(self.metric_kind, 3 | 4) && t.is_finite() {
            let t_pos = t.max(0.0);
            if t_pos >= self.flrw_t {
                self.flrw_a = self.flrw_integrate_a(self.flrw_t, self.flrw_a, t_pos);
                self.flrw_t = t_pos;
            } else {
                self.flrw_a = self.flrw_integrate_a(0.0, 1.0, t_pos);
                self.flrw_t = t_pos;
            }
            let th = (self.theta0.cos() / self.flrw_a).clamp(-1.0, 1.0).acos();
            return (th, th);
        }
        self.metric_thetas(t)
    }

    /// θ_x y θ_y uniformes de la métrica que depende del tiempo, en el instante t (rondas).
    /// `metric_kind`: 0 = fija, 1 = Einstein–de Sitter, 2 = onda gravitacional,
    /// 3 = expansión FLRW ΛCDM, 4 = expansión FLRW QCD-DE (Lee et al., ApJ 2026).
    pub fn metric_thetas(&self, t: f64) -> (f64, f64) {
        if !t.is_finite() {
            return (self.theta0, self.theta0);
        }
        let c0 = self.theta0.cos();
        match self.metric_kind {
            1 => {
                let base = (1.0 + t / self.metric_period.max(1e-9)).max(1e-12);
                let a = base.powf(2.0 / 3.0).min(self.metric_amp.max(1.0));
                let th = (c0 / a).clamp(-1.0, 1.0).acos();
                (th, th)
            }
            2 => {
                let h = (self.metric_amp * (2.0 * PI * t / self.metric_period.max(1e-9)).sin()).clamp(-0.999, 0.999);
                ((c0 / (1.0 + h).sqrt()).clamp(-1.0, 1.0).acos(), (c0 / (1.0 - h).sqrt()).clamp(-1.0, 1.0).acos())
            }
            3 | 4 => {
                let t_pos = t.max(0.0);
                let a = if t_pos == 0.0 {
                    1.0
                } else if t_pos >= self.flrw_t {
                    self.flrw_integrate_a(self.flrw_t, self.flrw_a, t_pos)
                } else {
                    self.flrw_integrate_a(0.0, 1.0, t_pos)
                };
                let th = (c0 / a).clamp(-1.0, 1.0).acos();
                (th, th)
            }
            _ => (self.theta0, self.theta0),
        }
    }
}

use crate::linalg::{m2x2_mul as m2_mul, M2x2 as M2};

fn light_rot(th: f64, sz: bool) -> M2 {
    let z = cx(0.0, 0.0);
    let (s, c) = (0.5 * th).sin_cos();
    if sz {
        [[cx(c, -s), z], [z, cx(c, s)]]
    } else {
        [[cx(c, 0.0), cx(0.0, -s)], [cx(0.0, -s), cx(c, 0.0)]]
    }
}

#[inline(always)]
fn light_dag(m: &M2) -> M2 {
    [[m[0][0].conj(), m[1][0].conj()], [m[0][1].conj(), m[1][1].conj()]]
}

/// Precalcula las matrices 1D `W_x(k_x)` (longitud `w`) y `W_y(k_y)` (longitud `h`) para evitar
/// recalcular funciones trigonométricas y 12 productos 2×2 por píxel en mallas 2D.
fn light_round_tables(thx: f64, thy: f64, w: usize, h: usize) -> (Vec<M2>, Vec<M2>) {
    let z = cx(0.0, 0.0);
    let (sx_th, cx_th) = thx.sin_cos();
    let cxm: M2 = [[cx(cx_th, 0.0), cx(0.0, -sx_th)], [cx(0.0, -sx_th), cx(cx_th, 0.0)]];
    let rx = light_rot(thx, false);
    let rxd = light_dag(&rx);
    let wx_tab: Vec<M2> = (0..w)
        .map(|x| {
            let kx = wavenumber(x, w);
            let (sk, ck) = kx.sin_cos();
            let sx: M2 = [[cx(ck, -sk), z], [z, cx(ck, sk)]];
            let ux = m2_mul(&sx, &cxm);
            m2_mul(&rx, &m2_mul(&ux, &m2_mul(&ux, &rxd)))
        })
        .collect();

    let s = FRAC_1_SQRT_2;
    let hm: M2 = [[cx(s, 0.0), cx(s, 0.0)], [cx(s, 0.0), cx(-s, 0.0)]];
    let (sy_th, cy_th) = thy.sin_cos();
    let czm: M2 = [[cx(cy_th, -sy_th), z], [z, cx(cy_th, sy_th)]];
    let ry = light_rot(thy, true);
    let ryd = light_dag(&ry);
    let wy_tab: Vec<M2> = (0..h)
        .map(|y| {
            let ky = wavenumber(y, h);
            let (sk, ck) = ky.sin_cos();
            let dy: M2 = [[cx(ck, -sk), z], [z, cx(ck, sk)]];
            let sy = m2_mul(&hm, &m2_mul(&dy, &hm));
            let uy = m2_mul(&sy, &czm);
            m2_mul(&ry, &m2_mul(&uy, &m2_mul(&uy, &ryd)))
        })
        .collect();
    (wx_tab, wy_tab)
}

/// Operador de una ronda en Fourier con θ_x y θ_y uniformes.
pub fn light_round_matrix(thx: f64, thy: f64, k: [f64; 2]) -> M2 {
    let z = cx(0.0, 0.0);
    // U_x = S_x·exp(−iθσ_x)
    let sx: M2 = [[C::from_polar(1.0, -k[0]), z], [z, C::from_polar(1.0, k[0])]];
    let (sx_th, cx_th) = thx.sin_cos();
    let cxm: M2 = [[cx(cx_th, 0.0), cx(0.0, -sx_th)], [cx(0.0, -sx_th), cx(cx_th, 0.0)]];
    let ux = m2_mul(&sx, &cxm);
    // U_y = H·diag(e^{−ik_y}, e^{ik_y})·H·exp(−iθσ_z)
    let s = FRAC_1_SQRT_2;
    let hm: M2 = [[cx(s, 0.0), cx(s, 0.0)], [cx(s, 0.0), cx(-s, 0.0)]];
    let dy: M2 = [[C::from_polar(1.0, -k[1]), z], [z, C::from_polar(1.0, k[1])]];
    let sy = m2_mul(&hm, &m2_mul(&dy, &hm));
    let czm: M2 = [[C::from_polar(1.0, -thy), z], [z, C::from_polar(1.0, thy)]];
    let uy = m2_mul(&sy, &czm);
    let rx = light_rot(thx, false);
    let ry = light_rot(thy, true);
    let wx = m2_mul(&rx, &m2_mul(&ux, &m2_mul(&ux, &light_dag(&rx))));
    let wy = m2_mul(&ry, &m2_mul(&uy, &m2_mul(&uy, &light_dag(&ry))));
    m2_mul(&wy, &wx)
}

/// Cuasi-energía (por ronda) y autovector de la banda superior (la de mayor ω = −arg λ).
/// Como W ∈ SU(2) (det W = 1), se obtiene en forma cerrada sin asignaciones mediante `su2_band`.
pub fn light_upper(thx: f64, thy: f64, k: [f64; 2]) -> (f64, [C; 2]) {
    let w = light_round_matrix(thx, thy, k);
    su2_band(&w, 1)
}

impl QuantumSpacetimeUniverse {
    pub(crate) fn light_alloc(&mut self) -> bool {
        let Some(n) = self.w.checked_mul(self.h) else {
            return false;
        };
        let est = n.checked_mul(10 * std::mem::size_of::<f64>() + 4 * std::mem::size_of::<C>());
        if !self.check_mode_budget(est, "el escenario de luz y horizonte") {
            return false;
        }
        let Some(th0) = self.scenario_state.light().map(|l| l.theta0) else {
            return false;
        };
        let (sn, cs) = th0.sin_cos();
        let (sh, ch) = (0.5 * th0).sin_cos();
        let mut th = [Vec::new(), Vec::new()];
        let mut cs_v = [Vec::new(), Vec::new()];
        let mut sn_v = [Vec::new(), Vec::new()];
        let mut ch_v = [Vec::new(), Vec::new()];
        let mut sh_v = [Vec::new(), Vec::new()];
        for half in 0..2 {
            let (Some(a), Some(b), Some(c), Some(d), Some(e)) = (
                crate::util::try_alloc_vec(n, th0),
                crate::util::try_alloc_vec(n, cs),
                crate::util::try_alloc_vec(n, sn),
                crate::util::try_alloc_vec(n, ch),
                crate::util::try_alloc_vec(n, sh),
            ) else {
                self.set_message("Memoria insuficiente para asignar el escenario de luz.");
                return false;
            };
            th[half] = a;
            cs_v[half] = b;
            sn_v[half] = c;
            ch_v[half] = d;
            sh_v[half] = e;
        }
        let Some(n2) = n.checked_mul(2) else {
            return false;
        };
        let (Some(psi), Some(tmp)) = (
            crate::util::try_alloc_vec(n2, cx(0.0, 0.0)),
            crate::util::try_alloc_vec(n2, cx(0.0, 0.0)),
        ) else {
            self.set_message("Memoria insuficiente para asignar el escenario de luz.");
            return false;
        };
        if let Some(l) = self.scenario_state.light_mut() {
            l.th = th;
            l.cs = cs_v;
            l.sn = sn_v;
            l.ch = ch_v;
            l.sh = sh_v;
            l.psi = psi;
            l.tmp = tmp;
            true
        } else {
            false
        }
    }

    /// Una ronda W = [R_y·U_y²·R_y†]·[R_x·U_x²·R_x†] (4 pasos de caminata).
    pub(crate) fn light_step(&mut self) {
        let (w, h) = (self.w, self.h);
        let n = w * h;
        let tracking = {
            let Some(l) = self.scenario_state.light_mut() else {
                return;
            };
            if l.psi.len() < 2 * n
                || l.tmp.len() < 2 * n
                || l.cs[0].len() < n
                || l.cs[1].len() < n
                || l.sn[0].len() < n
                || l.sn[1].len() < n
                || l.ch[0].len() < n
                || l.ch[1].len() < n
                || l.sh[0].len() < n
                || l.sh[1].len() < n
            {
                return;
            }
            // En métricas uniformes dependientes del tiempo (metric_kind != 0), usar los ángulos
            // escalares directamente sin rellenar 10 arreglos de tamaño `n` en cada ronda.
            let uni = if l.metric_kind != 0 {
                let (tx, ty) = l.advance_metric_thetas(l.rounds as f64 + 0.5);
                let (snx, csx) = tx.sin_cos();
                let (shx, chx) = (0.5 * tx).sin_cos();
                let (sny, csy) = ty.sin_cos();
                let (shy, chy) = (0.5 * ty).sin_cos();
                Some(([csx, snx, chx, shx], [csy, sny, chy, shy]))
            } else {
                None
            };
            let mut psi = std::mem::take(&mut l.psi);
            let mut tmp = std::mem::take(&mut l.tmp);
            // --- mitad x: R_x†, (moneda, desplazamiento)², R_x
            let rot_x = |p: &mut [C], i: usize, dagger: bool| {
                let (c, sh) = match uni {
                    Some((ux, _)) => (ux[2], ux[3]),
                    None => (l.ch[0][i], l.sh[0][i]),
                };
                let s = if dagger { sh } else { -sh };
                // cos(θ/2) ∓ i·sin(θ/2)·σ_x
                let (a, b) = (p[i], p[n + i]);
                p[i] = a * c + b * cx(0.0, s);
                p[n + i] = b * c + a * cx(0.0, s);
            };
            for i in 0..n {
                rot_x(&mut psi, i, true);
            }
            for _ in 0..2 {
                for i in 0..n {
                    let (c, s) = match uni {
                        Some((ux, _)) => (ux[0], ux[1]),
                        None => (l.cs[0][i], l.sn[0][i]),
                    };
                    let (a, b) = (psi[i], psi[n + i]);
                    psi[i] = a * c + b * cx(0.0, -s);
                    psi[n + i] = b * c + a * cx(0.0, -s);
                }
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        let xm = y * w + if x == 0 { w - 1 } else { x - 1 };
                        let xp = y * w + if x + 1 == w { 0 } else { x + 1 };
                        tmp[i] = psi[xm];
                        tmp[n + i] = psi[n + xp];
                    }
                }
                std::mem::swap(&mut psi, &mut tmp);
            }
            for i in 0..n {
                rot_x(&mut psi, i, false);
            }
            // --- mitad y: R_y†, (moneda e^{−iθσ_z}, desplazamiento en la base σ_x)², R_y
            let rot_y = |p: &mut [C], i: usize, dagger: bool| {
                let (c, sh) = match uni {
                    Some((_, uy)) => (uy[2], uy[3]),
                    None => (l.ch[1][i], l.sh[1][i]),
                };
                let s = if dagger { sh } else { -sh };
                p[i] *= cx(c, s);
                p[n + i] *= cx(c, -s);
            };
            for i in 0..n {
                rot_y(&mut psi, i, true);
            }
            let s = FRAC_1_SQRT_2;
            for _ in 0..2 {
                for i in 0..n {
                    let (c, sn) = match uni {
                        Some((_, uy)) => (uy[0], uy[1]),
                        None => (l.cs[1][i], l.sn[1][i]),
                    };
                    let (a, b) = (psi[i] * cx(c, -sn), psi[n + i] * cx(c, sn));
                    // a la base σ_x: (+, −) = H·(a, b)
                    psi[i] = (a + b) * s;
                    psi[n + i] = (a - b) * s;
                }
                for y in 0..h {
                    let ym = if y == 0 { h - 1 } else { y - 1 };
                    let yp = if y + 1 == h { 0 } else { y + 1 };
                    for x in 0..w {
                        let i = y * w + x;
                        let (p, m) = (psi[ym * w + x], psi[n + yp * w + x]);
                        tmp[i] = (p + m) * s;
                        tmp[n + i] = (p - m) * s;
                    }
                }
                std::mem::swap(&mut psi, &mut tmp);
            }
            for i in 0..n {
                rot_y(&mut psi, i, false);
            }
            l.psi = psi;
            l.tmp = tmp;
            l.rounds = l.rounds.wrapping_add(1);
            l.tracking
        };
        self.t = self.t.wrapping_add(4);
        if tracking {
            let c = self.light_circular_centroid();
            if c[0].is_finite() && c[1].is_finite() {
                if let Some(l) = self.scenario_state.light_mut() {
                    for (a, &len) in [w as f64, h as f64].iter().enumerate() {
                        if l.last[a].is_finite() && l.unwrapped[a].is_finite() {
                            l.unwrapped[a] += min_image(c[a] - l.last[a], len);
                        } else {
                            l.unwrapped[a] = c[a];
                        }
                    }
                    l.last = c;
                }
            }
        }
    }

    /// Centroide circular de |ψ|² mediante marginales 1D (O(W + H) evaluaciones trigonométricas,
    /// sin asignación en heap para W ≤ 1024; devuelve `[NaN, NaN]` si el campo está vacío).
    pub(crate) fn light_circular_centroid(&self) -> [f64; 2] {
        let Some(l) = self.scenario_state.light() else {
            return [f64::NAN, f64::NAN];
        };
        let (w, h) = (self.w, self.h);
        let n = w * h;
        if w == 0 || h == 0 || l.psi.len() < 2 * n {
            return [f64::NAN, f64::NAN];
        }
        let mut stack_cols = [0.0f64; 1024];
        let mut heap_cols = if w > stack_cols.len() { vec![0.0f64; w] } else { Vec::new() };
        let col_sum: &mut [f64] = if w <= stack_cols.len() { &mut stack_cols[..w] } else { &mut heap_cols };
        let (mut cys, mut sys) = (0.0f64, 0.0f64);
        let inv_h = 2.0 * PI / h as f64;
        for y in 0..h {
            let row = y * w;
            let mut rsum = 0.0f64;
            for (x, cslot) in col_sum.iter_mut().enumerate().take(w) {
                let i = row + x;
                let e = l.psi[i].norm_sqr() + l.psi[n + i].norm_sqr();
                rsum += e;
                *cslot += e;
            }
            if rsum != 0.0 {
                let (sy, cy) = (inv_h * y as f64).sin_cos();
                cys += rsum * cy;
                sys += rsum * sy;
            }
        }
        let (mut cxs, mut sxs) = (0.0f64, 0.0f64);
        let inv_w = 2.0 * PI / w as f64;
        for (x, &csum) in col_sum.iter().enumerate() {
            if csum != 0.0 {
                let (sx, cx_v) = (inv_w * x as f64).sin_cos();
                cxs += csum * cx_v;
                sxs += csum * sx;
            }
        }
        let cx_out = crate::util::circular_mean_trig(sxs, cxs, w as f64);
        let cy_out = crate::util::circular_mean_trig(sys, cys, h as f64);
        [cx_out, cy_out]
    }

    fn light_inject(&mut self, x0: f64, y0: f64, sx: f64, sy: f64, k0: [f64; 2]) {
        let Some(th0) = self.scenario_state.light().map(|l| l.theta0) else {
            return;
        };
        let (w, h) = (self.w, self.h);
        let n = w * h;
        let (_, u0) = light_upper(th0, th0, k0);
        let est_inj = n.checked_mul(2 * std::mem::size_of::<C>());
        if !self.check_mode_budget(est_inj, "el escenario de luz y horizonte") {
            return;
        }
        let (Some(mut a), Some(mut b)) = (
            crate::util::try_alloc_vec(n, cx(0.0, 0.0)),
            crate::util::try_alloc_vec(n, cx(0.0, 0.0)),
        ) else {
            self.set_message("Memoria insuficiente para asignar el escenario de luz.");
            return;
        };
        for i in 0..n {
            let dx = min_image((i % w) as f64 - x0, w as f64);
            let dy = min_image((i / w) as f64 - y0, h as f64);
            let arg = dx * dx / (2.0 * sx * sx) + dy * dy / (2.0 * sy * sy);
            if arg > 40.0 {
                continue;
            }
            let e = C::from_polar((-arg).exp(), k0[0] * dx + k0[1] * dy);
            a[i] = e * u0[0];
            b[i] = e * u0[1];
        }
        let Some(mut fft) = self.take_fft() else {
            return;
        };
        fft.forward(&mut a);
        fft.forward(&mut b);
        let (wx_tab, wy_tab) = light_round_tables(th0, th0, w, h);
        for (y, wy) in wy_tab.iter().enumerate() {
            let row = y * w;
            for (x, wx) in wx_tab.iter().enumerate() {
                let i = row + x;
                let (_, v) = su2_band(&m2_mul(wy, wx), 1);
                let ov = v[0].conj() * a[i] + v[1].conj() * b[i];
                a[i] = v[0] * ov;
                b[i] = v[1] * ov;
            }
        }
        fft.inverse(&mut a);
        fft.inverse(&mut b);
        self.fft = Some(fft);
        let nrm: f64 = a.iter().chain(b.iter()).map(|c| c.norm_sqr()).sum();
        if !nrm.is_finite() || nrm <= 0.0 {
            return;
        }
        let s = 1.0 / nrm.sqrt();
        if let Some(l) = self.scenario_state.light_mut() {
            for i in 0..n {
                l.psi[i] += a[i] * s;
                l.psi[n + i] += b[i] * s;
            }
        }
        let c = self.light_circular_centroid();
        if let Some(l) = self.scenario_state.light_mut() {
            l.last = c;
            l.unwrapped = c;
            l.tracking = true;
        }
    }

    /// Amplitud de la componente de Fourier k de ψ proyectada sobre el autovector superior de la
    /// ronda con los θ actuales: (re, im).
    pub(crate) fn light_mode_amplitude(&self, k: [f64; 2]) -> C {
        let Some(l) = self.scenario_state.light() else {
            return cx(0.0, 0.0);
        };
        let (w, h) = (self.w, self.h);
        let n = w * h;
        let (tx, ty) = l.metric_thetas(l.rounds as f64);
        let (tx, ty) = if l.metric_kind == 0 { (l.theta0, l.theta0) } else { (tx, ty) };
        let (_, v) = light_upper(tx, ty, k);
        // Factorización separable O(W + H) en trigonométricas en lugar de O(W·H).
        let ph_x: Vec<C> = (0..w).map(|x| C::from_polar(1.0, -k[0] * x as f64)).collect();
        let (mut a, mut b) = (cx(0.0, 0.0), cx(0.0, 0.0));
        for y in 0..h {
            let phy = C::from_polar(1.0, -k[1] * y as f64);
            let row = y * w;
            let (mut ra, mut rb) = (cx(0.0, 0.0), cx(0.0, 0.0));
            for (x, &phx) in ph_x.iter().enumerate() {
                ra += l.psi[row + x] * phx;
                rb += l.psi[n + row + x] * phx;
            }
            a += ra * phy;
            b += rb * phy;
        }
        v[0].conj() * a + v[1].conj() * b
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.19 (escenario 4): n(r) = 1 + 2GM/√(r² + a²) centrado en (x, y), θ(r) = arccos(c₀/n) con
    /// c₀ = cos θ₀ (θ₀ = 0,3); gm = 0: medio uniforme.
    pub fn set_light_index(&mut self, gm: f32, x: f32, y: f32, softening: f32) {
        if self.scenario != 4 || ![gm, x, y, softening].iter().all(|v| v.is_finite()) {
            return;
        }
        let (w, h) = (self.w, self.h);
        let Some(l) = self.scenario_state.light_mut() else {
            return;
        };
        let gm = gm.max(0.0) as f64;
        l.gm = gm;
        l.src = [x as f64, y as f64];
        l.soft = (softening as f64).max(0.1);
        l.metric_kind = 0;
        let c0 = l.theta0.cos();
        for i in 0..w * h {
            let th = if gm == 0.0 {
                l.theta0
            } else {
                let dx = min_image((i % w) as f64 - x as f64, w as f64);
                let dy = min_image((i / w) as f64 - y as f64, h as f64);
                let nn = (1.0 + 2.0 * gm / (dx * dx + dy * dy + l.soft * l.soft).sqrt()).max(1e-6);
                (c0 / nn).clamp(-1.0, 1.0).acos()
            };
            l.set_theta(0, i, th);
            l.set_theta(1, i, th);
        }
    }

    /// n(r) en una celda (escenario luz).
    pub fn light_index_at(&self, x: i32, y: i32) -> f64 {
        let Some(l) = self.scenario_state.light() else {
            return 1.0;
        };
        if self.scenario != 4 {
            return 1.0;
        }
        if l.metric_kind != 0 {
            let (tx, _) = l.metric_thetas(l.rounds as f64);
            return l.theta0.cos() / tx.cos().max(1e-12);
        }
        let i = self.wrap_cell(x, y, 0);
        l.theta0.cos() / l.cs[0][i].max(1e-12)
    }

    /// §2.19: paquete con portadora (π/2 + q, π/2), proyectado sobre la banda superior de W(k).
    pub fn inject_light_packet(&mut self, x: f32, y: f32, sigma_x: f32, sigma_y: f32, q: f32) {
        if self.scenario != 4 || ![x, y, sigma_x, sigma_y, q].iter().all(|v| v.is_finite()) {
            return;
        }
        let sx = clamp_finite(sigma_x as f64, 0.5, 1e4, 1.0);
        let sy = clamp_finite(sigma_y as f64, 0.5, 1e4, 1.0);
        let qv = clamp_finite(q as f64, -1e6, 1e6, 0.0);
        self.light_inject(x as f64, y as f64, sx, sy, [0.5 * PI + qv, 0.5 * PI]);
    }

    /// La misma, con portadora (π/2, π/2 + q): viaja en y.
    pub fn inject_light_packet_y(&mut self, x: f32, y: f32, sigma: f32, q: f32) {
        if self.scenario != 4 || ![x, y, sigma, q].iter().all(|v| v.is_finite()) {
            return;
        }
        let s = clamp_finite(sigma as f64, 0.5, 1e4, 1.0);
        let qv = clamp_finite(q as f64, -1e6, 1e6, 0.0);
        self.light_inject(x as f64, y as f64, s, s, [0.5 * PI, 0.5 * PI + qv]);
    }

    /// §2.19, uniforme y dependiente del tiempo: 0 = nada; 1 = expansión Einstein–de Sitter
    /// a(t) = (1 + t/t₁)^(2/3) con t₁ = period (amplitude = a máximo); 2 = onda gravitacional
    /// h(t) = amplitude·sin(2πt/period); 3 = expansión FLRW ΛCDM; 4 = expansión FLRW QCD-DE.
    /// t en rondas desde ahora.
    pub fn set_light_metric_t(&mut self, kind: u32, amplitude: f32, period: f32) {
        if self.scenario != 4 || !(amplitude.is_finite() && period.is_finite()) {
            return;
        }
        if let Some(l) = self.scenario_state.light_mut() {
            l.metric_kind = kind.min(4);
            l.metric_amp = clamp_finite(amplitude as f64, -1e6, 1e6, 0.0);
            l.metric_period = clamp_finite(period as f64, 1e-6, 1e9, 1.0);
            l.rounds = 0;
            l.flrw_reset();
        }
        if kind == 0 {
            self.set_light_index(0.0, 0.0, 0.0, 4.0);
        }
    }

    /// Centroide sin envolver del paquete (seguido de ronda en ronda desde la inyección;
    /// devuelve `NaN` cuando el escenario luz no está activo o el campo está vacío).
    pub fn light_centroid(&self, axis: u32) -> f64 {
        self.scenario_state
            .light()
            .filter(|l| l.tracking)
            .map_or(f64::NAN, |l| l.unwrapped[(axis as usize).min(1)])
    }

    pub fn light_rounds(&self) -> u32 {
        self.scenario_state.light().map_or(0, |l| l.rounds)
    }

    /// Fase de la componente de Fourier k proyectada sobre el autovector superior de la ronda con
    /// los θ actuales (la frecuencia del modo central, §3.17, es su ritmo de giro).
    pub fn light_mode_phase(&self, kx: f32, ky: f32) -> f64 {
        let Some(l) = self.scenario_state.light() else {
            return 0.0;
        };
        if self.scenario != 4 || l.psi.len() != 2 * self.w * self.h || !(kx.is_finite() && ky.is_finite()) {
            return 0.0;
        }
        self.light_mode_amplitude([kx as f64, ky as f64]).arg()
    }
}

impl QuantumSpacetimeUniverse {
    /// Velocidad del cono (por paso) en la dirección (dx, dy) con θ uniforme, por autovalores:
    /// ω(|q|)/(4|q|) con |q| = 0,02 alrededor de (π/2, π/2).
    pub fn light_cone_speed(&self, theta: f32, dx: f32, dy: f32) -> f64 {
        if !(theta.is_finite() && dx.is_finite() && dy.is_finite()) {
            return 0.0;
        }
        let nn = (dx as f64).hypot(dy as f64);
        if !nn.is_finite() || nn < 1e-12 {
            return 0.0;
        }
        let default_th0 = self.scenario_state.light().map_or(0.3, |l| l.theta0);
        let th = clamp_finite(theta as f64, -1e6, 1e6, default_th0);
        let q = 0.02;
        let k = [0.5 * PI + q * dx as f64 / nn, 0.5 * PI + q * dy as f64 / nn];
        light_upper(th, th, k).0 / (4.0 * q)
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Cuasi-energía por ronda de la banda superior en k con los θ de la métrica en el instante t.
    pub fn light_band_energy(&self, kx: f32, ky: f32, t: f32) -> f64 {
        if !(kx.is_finite() && ky.is_finite() && t.is_finite()) {
            return 0.0;
        }
        let tf = clamp_finite(t as f64, -1e12, 1e12, 0.0);
        let (tx, ty) = self.scenario_state.light().map_or((0.3, 0.3), |l| l.metric_thetas(tf));
        light_upper(tx, ty, [kx as f64, ky as f64]).0
    }

    /// Cuasi-energía por ronda de la banda superior en k con θ_x y θ_y dados.
    pub fn light_band_energy_th(&self, thx: f32, thy: f32, kx: f32, ky: f32) -> f64 {
        if ![thx, thy, kx, ky].iter().all(|v| v.is_finite()) {
            return 0.0;
        }
        let default_th0 = self.scenario_state.light().map_or(0.3, |l| l.theta0);
        let thx_f = clamp_finite(thx as f64, -1e6, 1e6, default_th0);
        let thy_f = clamp_finite(thy as f64, -1e6, 1e6, default_th0);
        light_upper(thx_f, thy_f, [kx as f64, ky as f64]).0
    }

    /// Fracción de la norma en la banda superior (θ uniformes del instante actual).
    pub fn light_upper_weight(&mut self) -> f64 {
        let Some((tx, ty, psi_len)) = self.scenario_state.light().map(|l| {
            let (tx, ty) = if l.metric_kind == 0 { (l.theta0, l.theta0) } else { l.metric_thetas(l.rounds as f64) };
            (tx, ty, l.psi.len())
        }) else {
            return 0.0;
        };
        let (w, h) = (self.w, self.h);
        let n = w * h;
        if self.scenario != 4 || psi_len != 2 * n {
            return 0.0;
        }
        let Some(mut fft) = self.take_fft() else {
            return f64::NAN;
        };
        let (Some(mut a), Some(mut b)) = (
            crate::util::try_alloc_vec(n, cx(0.0, 0.0)),
            crate::util::try_alloc_vec(n, cx(0.0, 0.0)),
        ) else {
            self.fft = Some(fft);
            return f64::NAN;
        };
        if let Some(l) = self.scenario_state.light() {
            a.copy_from_slice(&l.psi[..n]);
            b.copy_from_slice(&l.psi[n..]);
        }
        fft.forward(&mut a);
        fft.forward(&mut b);
        self.fft = Some(fft);
        let (wx_tab, wy_tab) = light_round_tables(tx, ty, w, h);
        let (mut up, mut tot) = (0.0, 0.0);
        for (y, wy) in wy_tab.iter().enumerate() {
            let row = y * w;
            for (x, wx) in wx_tab.iter().enumerate() {
                let i = row + x;
                let (_, v) = su2_band(&m2_mul(wy, wx), 1);
                up += (v[0].conj() * a[i] + v[1].conj() * b[i]).norm_sqr();
                tot += a[i].norm_sqr() + b[i].norm_sqr();
            }
        }
        if tot > 0.0 {
            up / tot
        } else {
            0.0
        }
    }
}
