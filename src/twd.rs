//! Motor 3D sin dobladores (§2.25, escenario 7): Trotter simétrico (Strang) del hamiltoniano de
//! Wilson–Dirac H = Σ_x (m + 3r)·ψ†βψ + Σ_{x,j} [ψ†_{x+j}·M_j·e^{iqA_j(x)}·ψ_x + h.c.], con
//! M_j = (iα_j − r·β)/2, que en momentos da H(k) = Σ_j α_j sen k_j + β·(m + r·Σ_j(1 − cos k_j)).
//! - Cada término de enlace actúa sobre dos sitios; los enlaces de una dirección se separan en pares e
//!   impares (ladrillo), así que exp(−iτh) de una capa es un producto de compuertas de 8×8 exactas.
//! - Un paso: las seis capas (x par, x impar, y par, y impar, z par, z impar) con τ = dt/2, la
//!   compuerta local exp(−i·dt·(m + 3r)·β) y las seis capas en orden inverso. Error O(dt³) por paso.
//! - Acoplamiento U(1): g(θ) = D·g₀·D†, D = diag(1, e^{iθ}). La carga que mueve cada compuerta por su
//!   enlace es el cambio de |ψ_{x+j}|², así que la continuidad es exacta y Gauss también con E ← E − q·j;
//!   el campo sigue a Maxwell con c = 1 (E += dt·rot B, A −= dt·E).
//!
//! Los dobladores reciben la masa de Wilson m + 2r·(número de componentes π) y, con dt·E_máx < π, las
//! cuasi-energías no llegan a ±π: no hay pseudo-dobladores. El precio: avanza dt celdas por paso, no una.
//! El término de Wilson mezcla L y R: sirve para teorías vectoriales, no para el W quiral.

use crate::linalg::{eig, expm8};
pub use crate::linalg::G8;
use crate::rng::SplitMix64;
use crate::spinor::{cx, dirac_matrix, m4_zero, M4};
use crate::sun::C;
use crate::util::{clamp_finite, min_image};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

/// Compuertas del motor: g₀ = exp(−iτ·h_j) por dirección (τ = dt/2) y el paso local.
#[derive(Clone)]
pub struct TwdGates {
    pub m: f64,
    pub r: f64,
    pub dt: f64,
    pub g0: [G8; 3],
}

impl TwdGates {
    pub fn new(m: f64, r: f64, dt: f64) -> Self {
        let beta = dirac_matrix(2, 3);
        let mut g0 = [[[cx(0.0, 0.0); 8]; 8]; 3];
        for (j, g) in g0.iter_mut().enumerate() {
            let alpha = dirac_matrix(0, j);
            // M_j = (iα_j − r·β)/2; h = [[0, M†], [M, 0]] en la base (ψ_x, ψ_{x+j})
            let mut mm: M4 = m4_zero();
            for a in 0..4 {
                for b in 0..4 {
                    mm[a][b] = (alpha[a][b] * cx(0.0, 1.0) - beta[a][b] * r) * 0.5;
                }
            }
            let mut a8 = [[cx(0.0, 0.0); 8]; 8];
            for a in 0..4 {
                for b in 0..4 {
                    // −iτ·h
                    a8[4 + a][b] = mm[a][b] * cx(0.0, -0.5 * dt);
                    a8[a][4 + b] = mm[b][a].conj() * cx(0.0, -0.5 * dt);
                }
            }
            *g = expm8(&a8);
        }
        TwdGates { m, r, dt, g0 }
    }

    /// exp(−i·dt·(m + 3r)·β) (diagonal: β = diag(1, 1, −1, −1)).
    pub fn local(&self, m: f64) -> [C; 4] {
        let w = self.dt * (m + 3.0 * self.r);
        let (e1, e2) = (C::from_polar(1.0, -w), C::from_polar(1.0, w));
        [e1, e1, e2, e2]
    }
}

/// Caja periódica con torsión de Bloch: (L_x, L_y, L_z) sitios, twist_j = e^{iK_j} al cruzar el borde.
#[derive(Clone)]
pub struct TwdBox {
    pub dims: [usize; 3],
    pub twist: [C; 3],
}

impl TwdBox {
    #[inline(always)]
    pub fn n(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
    #[cfg_attr(not(feature = "research-batch"), allow(dead_code))]
    #[inline(always)]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims[1] + y) * self.dims[0] + x
    }
    #[inline(always)]
    pub fn coords(&self, i: usize) -> [usize; 3] {
        [i % self.dims[0], (i / self.dims[0]) % self.dims[1], i / (self.dims[0] * self.dims[1])]
    }
}

/// Una capa de compuertas: enlaces (x, x + ĵ) con x_j ≡ p (mod 2), recorrida por coordenadas
/// `(z, y, x)` con paso 2 sobre el eje `j` (sin divisiones enteras ni sitios descartados).
pub fn twd_layer(psi: &mut [C], bx: &TwdBox, j: usize, p: usize, g0: &G8, ph: &[C], cur: Option<&mut [f64]>) {
    let [lx, ly, lz] = bx.dims;
    if j >= 3
        || p >= 2
        || lx == 0
        || ly == 0
        || lz == 0
        || !lx.is_multiple_of(2)
        || !ly.is_multiple_of(2)
        || !lz.is_multiple_of(2)
    {
        return;
    }
    let Some(lxy) = lx.checked_mul(ly) else {
        return;
    };
    let Some(n) = lxy.checked_mul(lz) else {
        return;
    };
    if psi.len() < 4 * n || (!ph.is_empty() && ph.len() < 3 * n) {
        return;
    }
    if cur.as_ref().is_some_and(|c| c.len() < 3 * n) {
        return;
    }
    let mut cur = cur;
    let j_off = j * n;
    let twist_j = bx.twist[j];
    let (sx, stx) = if j == 0 { (p, 2) } else { (0, 1) };
    let (sy, sty) = if j == 1 { (p, 2) } else { (0, 1) };
    let (sz, stz) = if j == 2 { (p, 2) } else { (0, 1) };
    let mut z = sz;
    while z < lz {
        let z0 = z * lxy;
        let z_wrap = z + 1 == lz;
        let zp = if z_wrap { 0 } else { z + 1 } * lxy;
        let mut y = sy;
        while y < ly {
            let y0 = y * lx;
            let row = z0 + y0;
            let y_wrap = y + 1 == ly;
            let yp = if y_wrap { 0 } else { y + 1 } * lx;
            let mut x = sx;
            while x < lx {
                let i = row + x;
                let (k, wrap) = match j {
                    0 => {
                        let w = x + 1 == lx;
                        (row + if w { 0 } else { x + 1 }, w)
                    }
                    1 => (z0 + yp + x, y_wrap),
                    _ => (zp + y0 + x, z_wrap),
                };
                let tw = if wrap { twist_j } else { cx(1.0, 0.0) };
                let e = if ph.is_empty() { cx(1.0, 0.0) } else { ph[j_off + i] };
                // D†·v con D = diag(1, e^{iθ}); la torsión de Bloch lleva ψ_{x+j} al marco de la celda
                let mut v = [cx(0.0, 0.0); 8];
                for a in 0..4 {
                    v[a] = psi[4 * i + a];
                    v[4 + a] = psi[4 * k + a] * tw * e.conj();
                }
                let before: f64 = (0..4).map(|a| psi[4 * k + a].norm_sqr()).sum();
                let mut w = [cx(0.0, 0.0); 8];
                for (wa, row_g) in w.iter_mut().zip(g0.iter()) {
                    let mut s = cx(0.0, 0.0);
                    for (&gab, &vb) in row_g.iter().zip(v.iter()) {
                        s += gab * vb;
                    }
                    *wa = s;
                }
                let back = e * tw.conj();
                for a in 0..4 {
                    psi[4 * i + a] = w[a];
                    psi[4 * k + a] = w[4 + a] * back;
                }
                if let Some(cu) = cur.as_deref_mut() {
                    let after: f64 = (0..4).map(|a| psi[4 * k + a].norm_sqr()).sum();
                    cu[j_off + i] += after - before;
                }
                x += stx;
            }
            y += sty;
        }
        z += stz;
    }
}

/// Un paso de Strang: seis capas con τ = dt/2, el paso local con la masa m y las seis en orden inverso.
pub fn twd_step(psi: &mut [C], bx: &TwdBox, gates: &TwdGates, m: f64, ph: &[C], cur: Option<&mut [f64]>) {
    let order = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)];
    let mut cur = cur;
    for &(j, p) in &order {
        twd_layer(psi, bx, j, p, &gates.g0[j], ph, cur.as_deref_mut());
    }
    let loc = gates.local(m);
    for (i, z) in psi.iter_mut().enumerate() {
        *z *= loc[i % 4];
    }
    for &(j, p) in order.iter().rev() {
        twd_layer(psi, bx, j, p, &gates.g0[j], ph, cur.as_deref_mut());
    }
}

/// El paso de "orden simple" (sin simetrizar): seis capas con τ = dt (dos veces dt/2) y el local.
pub fn twd_step_simple(psi: &mut [C], bx: &TwdBox, gates: &TwdGates, m: f64) {
    let order = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)];
    for &(j, p) in &order {
        twd_layer(psi, bx, j, p, &gates.g0[j], &[], None);
        twd_layer(psi, bx, j, p, &gates.g0[j], &[], None);
    }
    let loc = gates.local(m);
    for (i, z) in psi.iter_mut().enumerate() {
        *z *= loc[i % 4];
    }
}

/// La celda de 2×2×2 (32 componentes) con momento de celda K (torsión e^{iK_j}).
pub fn cell_box(k: [f64; 3]) -> TwdBox {
    TwdBox { dims: [2, 2, 2], twist: [C::from_polar(1.0, k[0]), C::from_polar(1.0, k[1]), C::from_polar(1.0, k[2])] }
}

/// Matriz (fila mayor) del paso en una caja pequeña, aplicándolo a la base.
pub fn box_step_matrix(bx: &TwdBox, gates: &TwdGates, m: f64, ph: &[C], simple: bool) -> Vec<C> {
    let d = 4 * bx.n();
    let mut out = vec![cx(0.0, 0.0); d * d];
    for col in 0..d {
        let mut v = vec![cx(0.0, 0.0); d];
        v[col] = cx(1.0, 0.0);
        if simple {
            twd_step_simple(&mut v, bx, gates, m);
        } else {
            twd_step(&mut v, bx, gates, m, ph, None);
        }
        for r in 0..d {
            out[r * d + col] = v[r];
        }
    }
    out
}

/// Autovalores y una base ortonormal de autovectores de un operador unitario (Gram–Schmidt dentro de
/// los grupos degenerados sin desplazar índices respecto a `vals`), ordenados por cuasi-energía ε = −arg λ.
pub fn unitary_eigen(mat: Vec<C>, d: usize) -> (Vec<f64>, Vec<Vec<C>>) {
    if d == 0 || mat.len() != d * d {
        return (Vec::new(), Vec::new());
    }
    let e = eig(mat, d);
    if e.values.len() < d
        || e.vectors.len() < d
        || e.values.iter().any(|l| !l.re.is_finite() || !l.im.is_finite())
    {
        return (Vec::new(), Vec::new());
    }
    let eps: Vec<f64> = e.values.iter().map(|l| -l.arg()).collect();
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| eps[i].total_cmp(&eps[j]));
    let vals: Vec<f64> = order.iter().map(|&i| eps[i]).collect();
    let raw: Vec<Vec<C>> = order.iter().map(|&i| e.vectors[i].clone()).collect();

    // Ortonormalizar EXCLUSIVAMENTE dentro de cada bloque degenerado (módulo 2π en el corte ±π)
    // para que ningún bloque colapsado desplace los autovectores de los autovalores posteriores.
    let ang_dist = |a: f64, b: f64| ((a - b + PI).rem_euclid(2.0 * PI) - PI).abs();
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let mut i = 0usize;
    while i < d {
        let mut j = i + 1;
        while j < d && ang_dist(vals[j], vals[i]) < 1e-8 {
            j += 1;
        }
        clusters.push((i..j).collect());
        i = j;
    }
    if clusters.len() >= 2 {
        let first_v = vals[clusters[0][0]];
        let last_v = clusters
            .last()
            .and_then(|cl| cl.last())
            .map_or(f64::NAN, |&slot| vals[slot]);
        if ang_dist(first_v, last_v) < 1e-8 {
            if let Some(last_cl) = clusters.pop() {
                clusters[0].extend(last_cl);
            }
        }
    }
    let mut vecs: Vec<Option<Vec<C>>> = vec![None; d];
    let mut missing: Vec<usize> = Vec::new();
    for cluster in clusters {
        let cluster_raw: Vec<Vec<C>> = cluster.iter().map(|&slot| raw[slot].clone()).collect();
        let ortho = crate::linalg::orthonormalize_columns(&cluster_raw, 1e-12);
        let kept = ortho.len().min(cluster.len());
        for (k, v) in ortho.into_iter().take(kept).enumerate() {
            vecs[cluster[k]] = Some(v);
        }
        for &slot in &cluster[kept..] {
            missing.push(slot);
        }
    }

    // Completar únicamente las ranuras colapsadas en el complemento ortogonal de los demás bloques
    if !missing.is_empty() {
        let mut basis: Vec<Vec<C>> = vecs.iter().filter_map(|v| v.clone()).collect();
        for slot in missing {
            let mut chosen: Option<Vec<C>> = None;
            for cand in 0..d {
                let mut v = vec![cx(0.0, 0.0); d];
                v[cand] = cx(1.0, 0.0);
                let mut nrm = 1.0f64;
                for pass in 0..2 {
                    for prev in &basis {
                        let dot: C = prev.iter().zip(&v).map(|(p, c)| p.conj() * c).sum();
                        for (c, &p) in v.iter_mut().zip(prev) {
                            *c -= dot * p;
                        }
                    }
                    let new_nrm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                    if pass == 0 && new_nrm >= 0.7 * nrm {
                        nrm = new_nrm;
                        break;
                    }
                    nrm = new_nrm;
                }
                if nrm.is_finite() && nrm > 1e-10 {
                    let inv = 1.0 / nrm;
                    for z in &mut v {
                        *z *= inv;
                    }
                    chosen = Some(v);
                    break;
                }
            }
            let filled = chosen.unwrap_or_else(|| raw[slot].clone());
            basis.push(filled.clone());
            vecs[slot] = Some(filled);
        }
    }

    let final_vecs: Vec<Vec<C>> = vecs
        .into_iter()
        .enumerate()
        .map(|(idx, v)| v.unwrap_or_else(|| raw[idx].clone()))
        .collect();
    (vals, final_vecs)
}

fn fib_dirs(n: usize) -> Vec<[f64; 3]> {
    crate::pairs::fibonacci_dirs(n)
}

/// Estado del escenario 7 en la malla del universo.
pub struct Twd {
    pub active: bool,
    pub gates: Option<TwdGates>,
    pub q: f64,
    pub dynamic: bool,
    pub psi: Vec<C>,
    pub e: Vec<f64>,
    pub a: Vec<f64>,
    pub j: Vec<f64>,
    pub g_ref: Vec<f64>,
    /// Búferes reutilizables por paso para evitar asignaciones en `twd_step_universe`.
    pub ph_buf: Vec<C>,
    pub plaq_buf: Vec<f64>,
    pub force_buf: Vec<f64>,
}

impl Twd {
    pub fn new() -> Self {
        Twd {
            active: false,
            gates: None,
            q: 0.0,
            dynamic: false,
            psi: Vec::new(),
            e: Vec::new(),
            a: Vec::new(),
            j: Vec::new(),
            g_ref: Vec::new(),
            ph_buf: Vec::new(),
            plaq_buf: Vec::new(),
            force_buf: Vec::new(),
        }
    }
}

impl QuantumSpacetimeUniverse {
    fn twd_ready(&self) -> bool {
        self.scenario_state.twd().is_some_and(|twd| {
            twd.active
                && twd.gates.is_some()
                && twd.psi.len() == 4 * self.n
                && twd.e.len() == 3 * self.n
                && twd.a.len() == 3 * self.n
        })
    }

    fn twd_box(&self) -> TwdBox {
        TwdBox { dims: [self.w, self.h, self.d], twist: [cx(1.0, 0.0); 3] }
    }

    /// Un paso del escenario 7: fermiones (con las corrientes) y, con el campo dinámico, E ← E − q·j y
    /// Maxwell con c = 1 subpasado para estabilidad CFL incondicional (dt ≤ 1,0).
    pub(crate) fn twd_step_universe(&mut self) {
        if !self.twd_ready() {
            return;
        }
        let bx = self.twd_box();
        let (w, h, d, n) = (self.w, self.h, self.d, self.n);
        let wh = w * h;
        let Some(twd) = self.scenario_state.twd_mut() else {
            return;
        };
        let q = twd.q;
        let mut ph = std::mem::take(&mut twd.ph_buf);
        if q != 0.0 {
            if ph.len() != 3 * n {
                let Some(v) = crate::util::try_alloc_vec(3 * n, cx(1.0, 0.0)) else {
                    self.set_message("Memoria insuficiente en las fases de Wilson–Dirac 3D.");
                    return;
                };
                ph = v;
            }
            for (dst, &av) in ph.iter_mut().zip(&twd.a) {
                *dst = C::from_polar(1.0, q * av);
            }
        }
        let ph_slice: &[C] = if q != 0.0 { &ph } else { &[] };
        let mut psi = std::mem::take(&mut twd.psi);
        let mut cur = std::mem::take(&mut twd.j);
        cur.fill(0.0);
        let Some(gates) = twd.gates.as_ref() else {
            twd.psi = psi;
            twd.ph_buf = ph;
            twd.j = cur;
            return;
        };
        let m = gates.m;
        let dt = gates.dt;
        // Preasignar búferes de Maxwell antes de mutar `psi`/`e` para no dejar el paso a medias ante OOM.
        let mut plaq_pre = Vec::new();
        let mut force_pre = Vec::new();
        if twd.dynamic {
            plaq_pre = std::mem::take(&mut twd.plaq_buf);
            if plaq_pre.len() != 3 * n {
                let Some(v) = crate::util::try_alloc_vec(3 * n, 0.0f64) else {
                    twd.psi = psi;
                    twd.ph_buf = ph;
                    twd.j = cur;
                    self.set_message("Memoria insuficiente en el paso de Maxwell de Wilson–Dirac 3D.");
                    return;
                };
                plaq_pre = v;
            }
            force_pre = std::mem::take(&mut twd.force_buf);
            if force_pre.len() != 3 * n {
                let Some(v) = crate::util::try_alloc_vec(3 * n, 0.0f64) else {
                    twd.plaq_buf = plaq_pre;
                    twd.psi = psi;
                    twd.ph_buf = ph;
                    twd.j = cur;
                    self.set_message("Memoria insuficiente en el paso de Maxwell de Wilson–Dirac 3D.");
                    return;
                };
                force_pre = v;
            }
        }
        twd_step(&mut psi, &bx, gates, m, ph_slice, if twd.dynamic { Some(&mut cur) } else { None });
        twd.psi = psi;
        twd.ph_buf = ph;
        if twd.dynamic {
            for (ev, &cv) in twd.e.iter_mut().zip(&cur) {
                *ev -= q * cv;
            }
            // Subpasos de Maxwell estrictamente dentro de la condición CFL 3D: dt_sub < 1/√3
            let s = ((dt * 3.0_f64.sqrt()).floor() as usize + 1).max(1);
            let dt_sub = dt / s as f64;
            let mut plaq = plaq_pre;
            let mut force = force_pre;
            for _ in 0..s {
                // Una sola pasada de plaquetas por coordenadas (z, y, x) sin divisiones enteras:
                // 0 → B_01 (xy), 1 → B_12 (yz), 2 → B_20 (zx)
                let a = &twd.a;
                for z in 0..d {
                    let z0 = z * wh;
                    let zp = if z + 1 == d { 0 } else { z + 1 } * wh;
                    for y in 0..h {
                        let y0 = y * w;
                        let yp = if y + 1 == h { 0 } else { y + 1 } * w;
                        let row = z0 + y0;
                        let row_yp = z0 + yp;
                        let row_zp = zp + y0;
                        for x in 0..w {
                            let i = row + x;
                            let ix = row + if x + 1 == w { 0 } else { x + 1 };
                            let iy = row_yp + x;
                            let iz = row_zp + x;
                            plaq[i] = a[i] + a[n + ix] - a[iy] - a[n + i];
                            plaq[n + i] = a[n + i] + a[2 * n + iy] - a[n + iz] - a[2 * n + i];
                            plaq[2 * n + i] = a[2 * n + i] + a[iz] - a[2 * n + ix] - a[i];
                        }
                    }
                }
                for z in 0..d {
                    let z0 = z * wh;
                    let zm = if z == 0 { d - 1 } else { z - 1 } * wh;
                    for y in 0..h {
                        let y0 = y * w;
                        let ym = if y == 0 { h - 1 } else { y - 1 } * w;
                        let row = z0 + y0;
                        let row_ym = z0 + ym;
                        let row_zm = zm + y0;
                        for x in 0..w {
                            let i = row + x;
                            let imx = row + if x == 0 { w - 1 } else { x - 1 };
                            let imy = row_ym + x;
                            let imz = row_zm + x;
                            force[i] = (plaq[i] - plaq[imy]) + (plaq[2 * n + imz] - plaq[2 * n + i]);
                            force[n + i] = (plaq[imx] - plaq[i]) + (plaq[n + i] - plaq[n + imz]);
                            force[2 * n + i] = (plaq[2 * n + i] - plaq[2 * n + imx]) + (plaq[n + imy] - plaq[n + i]);
                        }
                    }
                }
                for ((e, a), &f) in twd.e[..3 * n]
                    .iter_mut()
                    .zip(&mut twd.a[..3 * n])
                    .zip(&force[..3 * n])
                {
                    *e += dt_sub * f;
                    *a -= dt_sub * *e;
                }
            }
            twd.plaq_buf = plaq;
            twd.force_buf = force;
        }
        twd.j = cur;
        self.t = self.t.wrapping_add(1);
    }

    fn twd_density(&self, i: usize) -> f64 {
        let Some(twd) = self.scenario_state.twd() else {
            return 0.0;
        };
        (0..4).map(|a| twd.psi[4 * i + a].norm_sqr()).sum()
    }

    fn twd_gauss_at(&self, i: usize) -> f64 {
        let Some(twd) = self.scenario_state.twd() else {
            return 0.0;
        };
        let n = self.n;
        let mut div = 0.0;
        for a in 0..3 {
            div += twd.e[a * n + i] - twd.e[a * n + self.nb(i, a, -1)];
        }
        div - twd.q * self.twd_density(i)
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.25 (escenario 7): Trotter simétrico de Wilson–Dirac en compuertas de dos sitios; dt ≤ 0,5 (se
    /// admite hasta 1 con un aviso, para ver cómo aparecen los pseudo-dobladores).
    /// Con q ≠ 0 y `field_dynamic`, el U(1) es dinámico (Maxwell con c = 1); con q ≠ 0 y sin él, A es un
    /// fondo fijo. La malla tiene que ser 3D con lados pares.
    pub fn set_scenario_twd(&mut self, m: f32, r: f32, dt: f32, q: f32, field_dynamic: bool) -> bool {
        self.message.clear();
        if self.dim != 3 || !self.w.is_multiple_of(2) || !self.h.is_multiple_of(2) || !self.d.is_multiple_of(2) {
            self.set_message("El motor sin dobladores necesita una malla 3D con lados pares (§2.25).");
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        if self.n > 262_144 {
            self.set_message("En WebAssembly el escenario sin dobladores admite hasta 64³ celdas para evitar desbordar memoria.");
            return false;
        }
        let m = clamp_finite(m as f64, -10.0, 10.0, 0.1);
        let r = clamp_finite(r as f64, 0.0, 10.0, 1.0);
        let dt = clamp_finite(dt as f64, 0.01, 1.0, 0.3);
        let q = clamp_finite(q as f64, -10.0, 10.0, 0.0);
        let dynamic = field_dynamic && q != 0.0;
        // Huella real por celda:
        //   psi (4 C = 64 B) + e/a/j/g_ref (10 f64 = 80 B)
        //   + ph_buf (3 C = 48 B si q != 0) + plaq_buf/force_buf (6 f64 = 48 B si dynamic).
        let bytes_per_cell = 4 * std::mem::size_of::<C>()
            + 10 * std::mem::size_of::<f64>()
            + if q != 0.0 { 3 * std::mem::size_of::<C>() } else { 0 }
            + if dynamic { 6 * std::mem::size_of::<f64>() } else { 0 };
        let est_twd = self.n.checked_mul(bytes_per_cell);
        if !self.check_mode_budget(est_twd, "el escenario Wilson–Dirac 3D") {
            return false;
        }
        let n = self.n;
        let (Some(psi), Some(e), Some(a), Some(j), Some(g_ref)) = (
            crate::util::try_alloc_vec(4 * n, cx(0.0, 0.0)),
            crate::util::try_alloc_vec(3 * n, 0.0f64),
            crate::util::try_alloc_vec(3 * n, 0.0f64),
            crate::util::try_alloc_vec(3 * n, 0.0f64),
            crate::util::try_alloc_vec(n, 0.0f64),
        ) else {
            self.set_message("Memoria insuficiente para asignar el escenario Wilson–Dirac 3D.");
            return false;
        };
        if self.scenario != 7 {
            self.set_scenario_core(7, false);
        }
        if dt > 0.5 {
            self.set_message("dt > 0,5: las cuasi-energías de los dobladores se acercan a ±π (pseudo-dobladores); el motor necesita dt ≲ 0,5.");
        }
        let mut twd = Twd::new();
        twd.gates = Some(TwdGates::new(m, r, dt));
        twd.q = q;
        twd.dynamic = dynamic;
        twd.psi = psi;
        twd.e = e;
        twd.a = a;
        twd.j = j;
        twd.g_ref = g_ref;
        twd.active = true;
        self.scenario_state = crate::ScenarioState::WilsonDirac3d(Box::new(twd));
        self.t = 0;
        self.sync_engine();
        true
    }

    /// Paquete gaussiano de la banda positiva del Wilson–Dirac continuo en k₀ (P₊ aplicado a (1, 0, 0,
    /// 0)), de norma `amount`; guarda la ley de Gauss como referencia.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_twd_packet(&mut self, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, amount: f32) {
        if !self.twd_ready() {
            return;
        }
        let x = clamp_finite(x as f64, -1e6, 1e6, 0.0);
        let y = clamp_finite(y as f64, -1e6, 1e6, 0.0);
        let z = clamp_finite(z as f64, -1e6, 1e6, 0.0);
        let k = [
            clamp_finite(kx as f64, -1e6, 1e6, 0.0),
            clamp_finite(ky as f64, -1e6, 1e6, 0.0),
            clamp_finite(kz as f64, -1e6, 1e6, 0.0),
        ];
        let amount = clamp_finite(amount as f64, 0.0, 1e6, 1.0);
        let Some((gm_m, gm_r)) = self.scenario_state.twd().and_then(|t| t.gates.as_ref()).map(|g| (g.m, g.r)) else {
            return;
        };
        let mw = gm_m + gm_r * k.iter().map(|v| 1.0 - v.cos()).sum::<f64>();
        let beta = dirac_matrix(2, 3);
        let mut hk = m4_zero();
        for a in 0..4 {
            for b in 0..4 {
                hk[a][b] = beta[a][b] * mw;
                for (j, kj) in k.iter().enumerate() {
                    hk[a][b] += dirac_matrix(0, j)[a][b] * kj.sin();
                }
            }
        }
        let en = (mw * mw + k.iter().map(|v| v.sin().powi(2)).sum::<f64>()).sqrt().max(1e-12);
        // P₊·e_c = ½(e_c + H·e_c/E): probar e₀ primero y caer a e₂ cuando m_W < 0 en k = 0 (P₊·e₀ = 0)
        let mut sp = [cx(0.0, 0.0); 4];
        let mut s2 = 0.0f64;
        for &c_idx in &[0usize, 2, 1, 3] {
            for (a, spa) in sp.iter_mut().enumerate() {
                *spa = (hk[a][c_idx] / en + if a == c_idx { cx(1.0, 0.0) } else { cx(0.0, 0.0) }) * 0.5;
            }
            s2 = sp.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
            if s2 > 1e-6 {
                break;
            }
        }
        if s2 <= 1e-30 {
            return;
        }
        let (w, h, d) = (self.w as f64, self.h as f64, self.d as f64);
        let sg = clamp_finite(sigma as f64, 0.5, 1e4, 1.0);
        let inv_2sg2 = 1.0 / (2.0 * sg * sg);
        // Dos pasadas sin heap (evita asignar `Vec<C>` de hasta 4 MiB en 64³ y omite sin/cos en pasada 1, B-5).
        let mut norm = 0.0;
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            let (dx, dy, dz) = (min_image(px as f64 - x, w), min_image(py as f64 - y, h), min_image(pz as f64 - z, d));
            let arg = (dx * dx + dy * dy + dz * dz) * inv_2sg2;
            if arg > 40.0 {
                continue;
            }
            norm += (-2.0 * arg).exp();
        }
        if norm <= 1e-300 {
            return;
        }
        let sc = amount.sqrt() / norm.sqrt() / s2;
        let sp_sc = [sp[0] * sc, sp[1] * sc, sp[2] * sc, sp[3] * sc];
        let (wu, hu, n_cells) = (self.w, self.h, self.n);
        if let Some(twd) = self.scenario_state.twd_mut() {
            for i in 0..n_cells {
                let px = i % wu;
                let py = (i / wu) % hu;
                let pz = i / (wu * hu);
                let (dx, dy, dz) = (min_image(px as f64 - x, w), min_image(py as f64 - y, h), min_image(pz as f64 - z, d));
                let arg = (dx * dx + dy * dy + dz * dz) * inv_2sg2;
                if arg > 40.0 {
                    continue;
                }
                let amp = C::from_polar((-arg).exp(), k[0] * dx + k[1] * dy + k[2] * dz);
                for (a, &spa) in sp_sc.iter().enumerate() {
                    twd.psi[4 * i + a] += amp * spa;
                }
            }
        }
        self.twd_store_gauss();
    }

    /// Fondo U(1) aleatorio: A uniforme en [−amp, amp] por enlace (con E = 0).
    pub fn twd_random_field(&mut self, amp: f32, seed: u32) {
        if !self.twd_ready() || !amp.is_finite() {
            return;
        }
        let mut rng = SplitMix64::new(seed as u64 ^ 0x7D);
        if let Some(twd) = self.scenario_state.twd_mut() {
            twd.e.fill(0.0);
            for v in twd.a.iter_mut() {
                *v = amp as f64 * (2.0 * rng.next_f64() - 1.0);
            }
        }
        self.twd_store_gauss();
    }

    pub fn twd_norm(&self) -> f64 {
        if !self.twd_ready() {
            return 0.0;
        }
        (0..self.n).map(|i| self.twd_density(i)).sum()
    }

    /// Máximo de |G − G_ref| (Gauss), propagando `NaN`/`Inf`.
    pub fn twd_gauss_residual(&self) -> f64 {
        if !self.twd_ready() {
            return 0.0;
        }
        let Some(twd) = self.scenario_state.twd() else {
            return 0.0;
        };
        (0..self.n)
            .map(|i| (self.twd_gauss_at(i) - twd.g_ref.get(i).copied().unwrap_or(0.0)).abs())
            .fold(0.0, crate::util::max_propagating_nan)
    }

    /// Cuasi-energías por paso (32, ordenadas) del operador en la celda de 2×2×2 con momento de celda
    /// K; `simple` = orden sin simetrizar.
    pub fn twd_cell_spectrum(&self, kx: f32, ky: f32, kz: f32, simple: bool) -> Vec<f64> {
        let default_g;
        let g = match self.scenario_state.twd().and_then(|t| t.gates.as_ref()) {
            Some(g) => g,
            None => {
                default_g = TwdGates::new(0.1, 1.0, 0.3);
                &default_g
            }
        };
        let bx = cell_box([
            clamp_finite(kx as f64, -1e6, 1e6, 0.0),
            clamp_finite(ky as f64, -1e6, 1e6, 0.0),
            clamp_finite(kz as f64, -1e6, 1e6, 0.0),
        ]);
        let mat = box_step_matrix(&bx, g, g.m, &[], simple);
        let mut v: Vec<f64> = eig(mat, 32).values.iter().map(|l| -l.arg()).collect();
        v.sort_by(f64::total_cmp);
        v
    }

    /// Energías del Wilson–Dirac continuo en el momento por sitio k (las dos ramas, por espín).
    pub fn twd_wilson_dirac_energy(&self, kx: f32, ky: f32, kz: f32) -> f64 {
        let (m, r) = self
            .scenario_state
            .twd()
            .and_then(|t| t.gates.as_ref())
            .map(|g| (g.m, g.r))
            .unwrap_or((0.1, 1.0));
        let k = [
            clamp_finite(kx as f64, -1e6, 1e6, 0.0),
            clamp_finite(ky as f64, -1e6, 1e6, 0.0),
            clamp_finite(kz as f64, -1e6, 1e6, 0.0),
        ];
        let mw = m + r * k.iter().map(|v| 1.0 - v.cos()).sum::<f64>();
        (mw * mw + k.iter().map(|v| v.sin().powi(2)).sum::<f64>()).sqrt()
    }

    /// §3.23: Higgs → f f̄ con el motor y el mar lleno: m(t) = m_f + amplitude·cos(m_h·t), celda de 2×2×2,
    /// capa de 12 direcciones × 60 radios en |k| ± 0,06 alrededor de la resonancia. Pares por sitio y
    /// por unidad de tiempo.
    pub fn twd_pair_rate_higgs(&mut self, m_f: f32, m_h: f32, amplitude: f32, dt: f32, t_phys: f32) -> f64 {
        if !m_f.is_finite() || !m_h.is_finite() || !amplitude.is_finite() || !dt.is_finite() || dt <= 0.0 || !t_phys.is_finite() || t_phys <= 0.0 {
            return f64::NAN;
        }
        let mf = clamp_finite(m_f as f64, -10.0, 10.0, 0.1);
        let mh = clamp_finite(m_h as f64, 0.0, 10.0, 0.4);
        let dm = clamp_finite(amplitude as f64, -10.0, 10.0, 1e-3);
        if 0.5 * mh <= mf.abs() {
            return 0.0;
        }
        let dt = clamp_finite(dt as f64, 1e-3, 1.0, 0.1);
        let gates = TwdGates::new(mf, 1.0, dt);
        #[cfg(target_arch = "wasm32")]
        let max_steps = 5_000usize;
        #[cfg(not(target_arch = "wasm32"))]
        let max_steps = 10_000usize;
        let raw_steps = (t_phys as f64 / dt).round();
        if !raw_steps.is_finite() || raw_steps > max_steps as f64 {
            return f64::NAN;
        }
        let steps = (raw_steps as usize).max(1);
        let kres = ((0.5 * mh).powi(2) - mf * mf).sqrt();
        let dk = 0.06_f64.min((kres - 0.002).max(0.0));
        if dk <= 0.0 {
            return 0.0;
        }
        let (qmin, nr, dirs) = (kres - dk, 60usize, fib_dirs(12));
        let dq = (2.0 * dk) / nr as f64;
        let mut total = 0.0;
        let mut buf_a = vec![cx(0.0, 0.0); 32];
        let mut buf_b = vec![cx(0.0, 0.0); 32];
        for dir in &dirs {
            for ir in 0..nr {
                let q = qmin + (ir as f64 + 0.5) * dq;
                let kc = [2.0 * q * dir[0], 2.0 * q * dir[1], 2.0 * q * dir[2]];
                let bx = cell_box(kc);
                // operadores fijos: las capas hacia delante (P) y hacia atrás (Q)
                let (pm, qm) = half_matrices(&bx, &gates);
                let loc0 = gates.local(mf);
                let u0 = compose(&qm, &loc0, &pm);
                let (eps, vecs) = unitary_eigen(u0, 32);
                if eps.len() < 32 || vecs.len() < 32 || eps.iter().any(|v| !v.is_finite()) {
                    return f64::NAN;
                }
                // mar físico: los dos estados de la rama negativa más cercanos a 0
                let mut neg: Vec<usize> = (0..32).filter(|&i| eps[i] < 0.0).collect();
                neg.sort_by(|&a, &b| eps[b].total_cmp(&eps[a]));
                let mut occ: Vec<Vec<C>> = neg.iter().take(2).map(|&i| vecs[i].clone()).collect();
                for t in 0..steps {
                    // Punto medio (t + 0.5)·dt para preservar la simetría temporal de 2.º orden O(dt²) de Strang
                    let loc = gates.local(mf + dm * (mh * (t as f64 + 0.5) * dt).cos());
                    for v in occ.iter_mut() {
                        matvec_into(&pm, v, &mut buf_a);
                        for (i, (&za, dst)) in buf_a.iter().zip(buf_b.iter_mut()).enumerate() {
                            *dst = za * loc[i % 4];
                        }
                        matvec_into(&qm, &buf_b, v);
                    }
                }
                let mut nq = 0.0;
                for v in &occ {
                    for (i, b) in vecs.iter().enumerate() {
                        if eps[i] > 0.0 {
                            let ov: C = b.iter().zip(v).map(|(x, y)| x.conj() * y).sum();
                            nq += ov.norm_sqr();
                        }
                    }
                }
                total += 4.0 * PI / dirs.len() as f64 * q * q * dq / (2.0 * PI).powi(3) * nq;
            }
        }
        total / (steps as f64 * dt)
    }

    /// §3.23: probabilidad de par por espín de un modo con k⊥ fijo cuando un E uniforme barre k_z de
    /// ∓1,2 a ±1,2 (q·A_z(t) = −q·E·t en los enlaces z).
    pub fn twd_landau_zener(&mut self, m: f32, q_e: f32, k_perp: f32, dt: f32) -> f64 {
        if !m.is_finite() || !q_e.is_finite() || (q_e as f64).abs() < 1e-12 || !k_perp.is_finite() || !dt.is_finite() || dt <= 0.0 {
            return f64::NAN;
        }
        let dt = clamp_finite(dt as f64, 1e-3, 1.0, 0.05);
        let mf = clamp_finite(m as f64, -10.0, 10.0, 0.15);
        let qe = clamp_finite(q_e as f64, -10.0, 10.0, 0.1);
        if qe.abs() < 1e-12 {
            return f64::NAN;
        }
        let kp = clamp_finite(k_perp as f64, -10.0, 10.0, 0.0);
        let gates = TwdGates::new(mf, 1.0, dt);
        let k0 = [kp, 0.0, -1.2 * qe.signum()];
        let bx = cell_box([2.0 * k0[0], 2.0 * k0[1], 2.0 * k0[2]]);
        #[cfg(target_arch = "wasm32")]
        let max_steps = 15_000usize;
        #[cfg(not(target_arch = "wasm32"))]
        let max_steps = 50_000usize;
        let steps = ((2.4 / (qe.abs() * dt)).round() as usize).clamp(1, max_steps);
        let mut ph = [cx(1.0, 0.0); 24];
        let u0 = box_step_matrix(&bx, &gates, gates.m, &ph, false);
        let (eps, vecs) = unitary_eigen(u0, 32);
        if eps.len() < 32 || vecs.len() < 32 || eps.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        let mut neg: Vec<usize> = (0..32).filter(|&i| eps[i] < 0.0).collect();
        neg.sort_by(|&a, &b| eps[b].total_cmp(&eps[a]));
        let mut occ: Vec<Vec<C>> = neg.iter().take(2).map(|&i| vecs[i].clone()).collect();
        // q·A_z(t) = −q·E·t: la fase del enlace z es e^{iqA} = e^{−iqE·t}
        let mut qa = 0.0;
        for _ in 0..steps {
            let pz = C::from_polar(1.0, qa);
            ph[16..24].fill(pz);
            for v in occ.iter_mut() {
                twd_step(v, &bx, &gates, gates.m, &ph, None);
            }
            qa -= qe * dt;
        }
        let pz_end = C::from_polar(1.0, qa);
        ph[16..24].fill(pz_end);
        let u1 = box_step_matrix(&bx, &gates, gates.m, &ph, false);
        let (eps1, vecs1) = unitary_eigen(u1, 32);
        if eps1.len() < 32 || vecs1.len() < 32 || eps1.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        // rama física positiva: los dos estados positivos más cercanos a 0
        let mut pos: Vec<usize> = (0..32).filter(|&i| eps1[i] > 0.0).collect();
        pos.sort_by(|&a, &b| eps1[a].total_cmp(&eps1[b]));
        let mut p = 0.0;
        for v in &occ {
            for &i in pos.iter().take(2) {
                let ov: C = vecs1[i].iter().zip(v).map(|(x, y)| x.conj() * y).sum();
                p += ov.norm_sqr();
            }
        }
        p / 2.0
    }

    /// §3.23, reacción en 3D: el mar lleno en una rejilla de cells³ momentos de celda ((2·cells)³ sitios,
    /// condiciones antiperiódicas), E homogéneo a lo largo de z con E ← E − q·j_z y A_z ← A_z − dt·E.
    /// Devuelve [pasos + 1, E(t)…, energía total por sitio…]: el campo ½E² más la energía de Floquet de
    /// los fermiones, Σ ε/dt de los autovalores e^{−iε} del paso (cada 10 pasos; NaN en los demás).
    pub fn twd_homogeneous_run(&mut self, m: f32, q: f32, e0: f32, cells: u32, t_phys: f32, dt: f32) -> *const f64 {
        let m = clamp_finite(m as f64, -10.0, 10.0, 0.3);
        let q = clamp_finite(q as f64, -10.0, 10.0, 0.3);
        let e0 = clamp_finite(e0 as f64, -10.0, 10.0, 0.01);
        let dt = clamp_finite(dt as f64, 1e-3, 1.0, 0.2);
        let t_phys = clamp_finite(t_phys as f64, 0.0, 50_000.0, 200.0);
        let gates = TwdGates::new(m, 1.0, dt);
        #[cfg(target_arch = "wasm32")]
        let nc = (cells as usize).clamp(1, 6);
        #[cfg(not(target_arch = "wasm32"))]
        let nc = (cells as usize).clamp(1, 12);
        #[cfg(target_arch = "wasm32")]
        let max_steps = (250_000usize / (nc * nc * nc).max(1)).clamp(1, 5_000);
        #[cfg(not(target_arch = "wasm32"))]
        let max_steps = (2_000_000usize / (nc * nc * nc).max(1)).clamp(1, 20_000);
        let steps = ((t_phys / dt).round() as usize).clamp(0, max_steps);
        let nsites = (8 * nc * nc * nc) as f64;
        // mar: los 16 estados negativos del operador libre en cada K
        let mut sectors: Vec<(TwdBox, Vec<Vec<C>>)> = Vec::new();
        for ix in 0..nc {
            for iy in 0..nc {
                for iz in 0..nc {
                    // condiciones antiperiódicas (K = 2π(n + ½)/n_c): con las periódicas, la energía del
                    // mar de un toro finito tiene una curvatura negativa frente a un A uniforme (un
                    // artefacto de tamaño finito que decae con el tamaño) y el campo crece
                    let sh = 0.5;
                    let kk = [2.0 * PI * (ix as f64 + sh) / nc as f64, 2.0 * PI * (iy as f64 + sh) / nc as f64, 2.0 * PI * (iz as f64 + sh) / nc as f64];
                    let bx = cell_box(kk);
                    let (eps, vecs) = unitary_eigen(box_step_matrix(&bx, &gates, m, &[], false), 32);
                    if eps.len() < 32 || vecs.len() < 32 || eps.iter().any(|v| !v.is_finite()) {
                        self.batch.twd_out = vec![0.0];
                        return crate::util::slice_ptr_or_null(&self.batch.twd_out);
                    }
                    let occ: Vec<Vec<C>> = (0..32).filter(|&i| eps[i] < 0.0).map(|i| vecs[i].clone()).collect();
                    sectors.push((bx, occ));
                }
            }
        }
        let mut ph = [cx(1.0, 0.0); 24];
        let mut cur = [0.0f64; 24];
        let energy = |sectors: &[(TwdBox, Vec<Vec<C>>)], qa: f64, e: f64, ph_buf: &mut [C; 24]| -> f64 {
            ph_buf[16..24].fill(C::from_polar(1.0, qa));
            let mut ef = 0.0;
            for (bx, occ) in sectors {
                let (eps, vecs) = unitary_eigen(box_step_matrix(bx, &gates, m, ph_buf, false), 32);
                if eps.len() < 32 || vecs.len() < 32 || eps.iter().any(|v| !v.is_finite()) {
                    return f64::NAN;
                }
                for v in occ {
                    for (j, b) in vecs.iter().enumerate() {
                        let ov: C = b.iter().zip(v).map(|(x, y)| x.conj() * y).sum();
                        ef += eps[j] / dt * ov.norm_sqr();
                    }
                }
            }
            ef / nsites + 0.5 * e * e
        };
        let (mut e, mut a) = (e0, 0.0f64);
        let mut es = Vec::with_capacity(steps + 1);
        let mut en = Vec::with_capacity(steps + 1);
        es.push(e);
        en.push(energy(&sectors, q * a, e, &mut ph));
        for t in 0..steps {
            ph[16..24].fill(C::from_polar(1.0, q * a));
            let mut moved = 0.0;
            for (bx, occ) in sectors.iter_mut() {
                for v in occ.iter_mut() {
                    cur.fill(0.0);
                    twd_step(v, bx, &gates, m, &ph, Some(&mut cur));
                    moved += cur[16..24].iter().sum::<f64>();
                }
            }
            // carga por enlace z y por paso (8 enlaces z por celda)
            let jz = moved / nsites;
            e -= q * jz;
            a -= dt * e;
            es.push(e);
            if t % 10 == 9 || t + 1 == steps {
                en.push(energy(&sectors, q * a, e, &mut ph));
            } else {
                en.push(f64::NAN);
            }
        }
        let mut out = vec![es.len() as f64];
        out.extend_from_slice(&es);
        out.extend_from_slice(&en);
        self.batch.twd_out = out;
        crate::util::slice_ptr_or_null(&self.batch.twd_out)
    }

    /// Longitud en `f64` del resultado de `twd_homogeneous_run`.
    pub fn twd_homogeneous_len(&self) -> u32 {
        self.batch.twd_out.len() as u32
    }

    /// §3.23, anomalía en 3+1D (E ∥ B): plano transversal de L×L sitios en espacio real con `flux`
    /// cuantos (qB·L² = 2π·flux, gauge de Landau con costura), Bloch en z con nz momentos de celda (2
    /// sitios en z), mar lleno, E constante a lo largo de z. Devuelve dj_z/dt (corriente por sitio y por
    /// unidad de tiempo) dividida entre (qB/2π)(qE/π).
    #[allow(clippy::too_many_arguments)]
    pub fn twd_anomaly_run(&mut self, l: u32, flux: u32, q_e: f32, m: f32, dt: f32, nz: u32, t_phys: f32) -> f64 {
        if flux == 0 || !q_e.is_finite() || (q_e as f64).abs() < 1e-12 || !m.is_finite() || !dt.is_finite() || dt <= 0.0 || !t_phys.is_finite() || t_phys <= 0.0 {
            return f64::NAN;
        }
        #[cfg(target_arch = "wasm32")]
        let l = ((l as usize).clamp(2, 6) & !1).max(2);
        #[cfg(not(target_arch = "wasm32"))]
        let l = ((l as usize).clamp(2, 10) & !1).max(2);
        let dt = clamp_finite(dt as f64, 1e-3, 1.0, 0.2);
        let qe = clamp_finite(q_e as f64, -10.0, 10.0, 0.02);
        if qe.abs() < 1e-12 {
            return f64::NAN;
        }
        let mf = clamp_finite(m as f64, -10.0, 10.0, 0.0);
        let gates = TwdGates::new(mf, 1.0, dt);
        let area = (l * l) as i64;
        let mut flux_eff = (flux as i64).rem_euclid(area);
        if flux_eff * 2 > area {
            flux_eff -= area;
        }
        if flux_eff == 0 {
            return f64::NAN;
        }
        let qb = 2.0 * PI * flux_eff as f64 / (l * l) as f64;
        #[cfg(target_arch = "wasm32")]
        let nzz = (nz as usize).clamp(1, (576 / (l * l)).clamp(1, 24));
        #[cfg(not(target_arch = "wasm32"))]
        let nzz = (nz as usize).clamp(1, (1024 / (l * l)).clamp(1, 32));
        #[cfg(target_arch = "wasm32")]
        let max_steps = (120_000usize / (l * l * nzz).max(1)).clamp(4, 300);
        #[cfg(not(target_arch = "wasm32"))]
        let max_steps = (2_000_000usize / (l * l * nzz).max(1)).clamp(4, 5_000);
        let steps = ((t_phys as f64 / dt).round() as usize).clamp(4, max_steps);
        let mut sectors: Vec<(TwdBox, Vec<Vec<C>>)> = Vec::new();
        let n_box = l * l * 2;
        let Some(mut ph) = crate::util::try_alloc_vec(3 * n_box, cx(1.0, 0.0)) else {
            return f64::NAN;
        };
        let bx0 = TwdBox { dims: [l, l, 2], twist: [cx(1.0, 0.0); 3] };
        for i in 0..n_box {
            let c = bx0.coords(i);
            ph[n_box + i] = C::from_polar(1.0, qb * c[0] as f64);
            if c[0] == l - 1 {
                ph[i] = C::from_polar(1.0, -qb * l as f64 * c[1] as f64);
            }
        }
        for iz in 0..nzz {
            let kz = 2.0 * PI * iz as f64 / nzz as f64;
            let bx = TwdBox { dims: [l, l, 2], twist: [cx(1.0, 0.0), cx(1.0, 0.0), C::from_polar(1.0, kz)] };
            let d = 4 * n_box;
            let (eps, vecs) = unitary_eigen(box_step_matrix(&bx, &gates, gates.m, &ph, false), d);
            if eps.len() < d || vecs.len() < d || eps.iter().any(|v| !v.is_finite()) {
                return f64::NAN;
            }
            let occ: Vec<Vec<C>> = (0..d).filter(|&i| eps[i] < 0.0).map(|i| vecs[i].clone()).collect();
            sectors.push((bx, occ));
        }
        let nsites = (n_box * nzz) as f64;
        let mut js = Vec::with_capacity(steps);
        let mut cur = vec![0.0; 3 * n_box];
        let mut qa = 0.0;
        for _ in 0..steps {
            let pz = C::from_polar(1.0, qa);
            ph[2 * n_box..].fill(pz);
            let mut moved = 0.0;
            for (bx, occ) in sectors.iter_mut() {
                for v in occ.iter_mut() {
                    cur.fill(0.0);
                    twd_step(v, bx, &gates, gates.m, &ph, Some(&mut cur));
                    moved += cur[2 * n_box..].iter().sum::<f64>();
                }
            }
            js.push(moved / (nsites * dt));
            qa -= qe * dt;
        }
        // pendiente en la segunda mitad
        let t0 = steps / 2;
        let ts: Vec<f64> = (t0..steps).map(|t| (t + 1) as f64 * dt).collect();
        let slope = crate::util::fit_linear(&ts, &js[t0..]).1;
        slope / (qb / (2.0 * PI) * qe / PI)
    }
}

impl QuantumSpacetimeUniverse {
    /// Guarda la ley de Gauss actual como referencia.
    pub fn twd_store_gauss(&mut self) {
        if !self.twd_ready() {
            return;
        }
        let g: Vec<f64> = (0..self.n).map(|i| self.twd_gauss_at(i)).collect();
        if let Some(twd) = self.scenario_state.twd_mut() {
            twd.g_ref = g;
        }
    }

    /// Transformación gauge aleatoria (ψ → e^{iqχ}ψ, A → A + χ(r + â) − χ(r)).
    pub fn twd_random_gauge(&mut self, amp: f32, seed: u32) {
        if !self.twd_ready() || !amp.is_finite() {
            return;
        }
        let mut rng = SplitMix64::new(seed as u64 ^ 0x6A);
        let (w, h, d, n) = (self.w, self.h, self.d, self.n);
        let chi: Vec<f64> = (0..n).map(|_| amp as f64 * rng.gauss()).collect();
        if let Some(twd) = self.scenario_state.twd_mut() {
            let q = twd.q;
            for (i, &ci) in chi.iter().enumerate() {
                let p = C::from_polar(1.0, q * ci);
                for a in 0..4 {
                    twd.psi[4 * i + a] *= p;
                }
            }
            for a in 0..3 {
                for i in 0..n {
                    let x = i % w;
                    let y = (i / w) % h;
                    let z = i / (w * h);
                    let (nx, ny, nz) = match a {
                        0 => (if x + 1 == w { 0 } else { x + 1 }, y, z),
                        1 => (x, if y + 1 == h { 0 } else { y + 1 }, z),
                        _ => (x, y, if z + 1 == d { 0 } else { z + 1 }),
                    };
                    let ip = (nz * h + ny) * w + nx;
                    twd.a[a * n + i] += chi[ip] - chi[i];
                }
            }
        }
    }

    /// Distancia máxima entre las densidades de dos universos del escenario 7 (copias gauge).
    pub fn twd_density_distance(&self, other: &QuantumSpacetimeUniverse) -> f64 {
        if !self.twd_ready() || !other.twd_ready() || other.n != self.n {
            return f64::NAN;
        }
        (0..self.n)
            .map(|i| (self.twd_density(i) - other.twd_density(i)).abs())
            .fold(0.0, crate::util::max_propagating_nan)
    }
}

/// P (capas hacia delante con τ = dt/2) y Q (hacia atrás) de una caja pequeña, sin campo.
fn half_matrices(bx: &TwdBox, g: &TwdGates) -> (Vec<C>, Vec<C>) {
    let d = 4 * bx.n();
    let order = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)];
    let mut p = vec![cx(0.0, 0.0); d * d];
    let mut q = vec![cx(0.0, 0.0); d * d];
    for col in 0..d {
        let mut v = vec![cx(0.0, 0.0); d];
        v[col] = cx(1.0, 0.0);
        let mut w = v.clone();
        for &(j, pp) in &order {
            twd_layer(&mut v, bx, j, pp, &g.g0[j], &[], None);
        }
        for &(j, pp) in order.iter().rev() {
            twd_layer(&mut w, bx, j, pp, &g.g0[j], &[], None);
        }
        for r in 0..d {
            p[r * d + col] = v[r];
            q[r * d + col] = w[r];
        }
    }
    (p, q)
}

fn matvec_into(m: &[C], v: &[C], out: &mut [C]) {
    let d = v.len();
    for (r, dst) in out.iter_mut().enumerate().take(d) {
        let row = &m[r * d..(r + 1) * d];
        let mut s = cx(0.0, 0.0);
        for (a, b) in row.iter().zip(v) {
            s += a * b;
        }
        *dst = s;
    }
}

/// Q·diag(loc)·P.
fn compose(q: &[C], loc: &[C; 4], p: &[C]) -> Vec<C> {
    let d = (p.len() as f64).sqrt() as usize;
    let mut lp = p.to_vec();
    for r in 0..d {
        for c in 0..d {
            lp[r * d + c] *= loc[r % 4];
        }
    }
    let mut out = vec![cx(0.0, 0.0); d * d];
    for r in 0..d {
        for k in 0..d {
            let a = q[r * d + k];
            if a == cx(0.0, 0.0) {
                continue;
            }
            for c in 0..d {
                out[r * d + c] += a * lp[k * d + c];
            }
        }
    }
    out
}
