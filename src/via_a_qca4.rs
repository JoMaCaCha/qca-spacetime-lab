//! Fase 18 — Vía A: QCA 3+1D isotrópico de orden n = 4 en espacio real con acoplamiento U(1)
//! exacto (ley de Gauss a precisión de máquina), fotón real escalonado Yee-4 de orden n = 4 sin
//! birrefringencia ni dobladores, y auditoría comparada de los QCA de QED publicados:
//!   - Mlodinow & Brun (PRD 112, 074513, 2025)
//!   - Bisio, D'Ariano & Perinotti (Ann. Phys. 368, 177, 2016)
//!   - Eon, Di Molfetta, Magnifico & Arrighi (Quantum 7, 1179, 2023)
//!   - Nueva pareja n = 4: Fermión Iso-SC+FCC Wilson–Dirac (r = 2/√3, Yoshida–Suzuki S₄ en
//!     compuertas estrictamente locales de 2 sitios) + Fotón Yee-4 S₄.

use crate::linalg::{eig, expm8};
use crate::rng::SplitMix64;
use crate::spinor::{cx, dirac_matrix, m4_zero, M4};
use crate::sun::C;
use crate::twd::{TwdBox, G8};
use crate::util::clamp_finite;
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

/// Construye la compuerta unitaria 8×8 de dos sitios exp(−i τ h) con h = [[diag, M†], [M, diag]].
/// Al incluir diag = (r/2) β directamente en los enlaces SC, cada enlace cumple h_SC(k=0) = 0:
/// no queda ningún término O(1) no conmutativo en k → 0, evitando la renormalización espuria de c!
fn bond_gate_from_m(mm: &M4, diag_r: f64, tau: f64) -> G8 {
    let beta = dirac_matrix(2, 3);
    let mut a8 = [[cx(0.0, 0.0); 8]; 8];
    for a in 0..4 {
        for b in 0..4 {
            a8[4 + a][b] = mm[a][b] * cx(0.0, -tau);
            a8[a][4 + b] = mm[b][a].conj() * cx(0.0, -tau);
            if diag_r != 0.0 {
                let d = beta[a][b] * cx(0.0, -tau * 0.5 * diag_r);
                a8[a][b] += d;
                a8[4 + a][4 + b] += d;
            }
        }
    }
    expm8(&a8)
}

/// Las 9 direcciones de enlace del QCA isotrópico SC+FCC (3 SC + 6 FCC diagonales de cara):
/// H_iso(k) = Σ_a ⅓ sin(k_a)(1 + cos k_b + cos k_c) α_a + r Σ_a (1 − cos k_a) β.
/// Cada enlace FCC se reparte simétricamente entre sus dos caminos en L sobre enlaces cúbicos U(1)
/// (garantizando invariancia gauge exacta y ley de Gauss exacta a < 10⁻¹⁴!).
struct IsoBondSpec {
    /// Desplazamiento (dx, dy, dz) en {−1, 0, +1}.
    delta: [isize; 3],
    /// Eje cuya paridad (c[par_axis] % 2) particiona los enlaces en dos capas disjuntas.
    par_axis: usize,
    /// Camino en L sobre enlaces cúbicos: lista de (eje, signo ±1). 1 paso para SC, 2 para FCC.
    path_a: [(usize, isize); 2],
    path_b: [(usize, isize); 2],
    is_fcc: bool,
    m_mat: M4,
}

fn build_iso_bonds(r_wilson: f64) -> Vec<IsoBondSpec> {
    let beta = dirac_matrix(2, 3);
    let alphas = [dirac_matrix(0, 0), dirac_matrix(0, 1), dirac_matrix(0, 2)];
    let mut specs = Vec::with_capacity(9);

    // 3 enlaces SC: M_j = (i/6) α_j − (r/2) β  ⇒  ⅓ sin(k_j) α_j − r cos(k_j) β
    for (j, alpha_j) in alphas.iter().enumerate() {
        let mut mm = m4_zero();
        for a in 0..4 {
            for b in 0..4 {
                mm[a][b] = alpha_j[a][b] * cx(0.0, 1.0 / 6.0) - beta[a][b] * (0.5 * r_wilson);
            }
        }
        let mut d = [0isize; 3];
        d[j] = 1;
        specs.push(IsoBondSpec {
            delta: d,
            par_axis: j,
            path_a: [(j, 1), (0, 0)],
            path_b: [(j, 1), (0, 0)],
            is_fcc: false,
            m_mat: mm,
        });
    }

    // 6 enlaces FCC (pares (a, b) con signos (+1,+1) y (+1,−1)):
    // M_{a,b,s} = (i/12)(α_a + s α_b)  ⇒  ⅙ sin(k_a + s k_b)(α_a + s α_b)
    // La suma sobre s = ±1 da ⅓ sin(k_a) cos(k_b) α_a + ⅓ cos(k_a) sin(k_b) α_b.
    let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
    for &(ax, bx) in &pairs {
        for &sb in &[1isize, -1isize] {
            let mut mm = m4_zero();
            for a in 0..4 {
                for b in 0..4 {
                    mm[a][b] = (alphas[ax][a][b] + alphas[bx][a][b] * (sb as f64)) * cx(0.0, 1.0 / 12.0);
                }
            }
            let mut d = [0isize; 3];
            d[ax] = 1;
            d[bx] = sb;
            specs.push(IsoBondSpec {
                delta: d,
                par_axis: ax,
                path_a: [(ax, 1), (bx, sb)],
                path_b: [(bx, sb), (ax, 1)],
                is_fcc: true,
                m_mat: mm,
            });
        }
    }
    specs
}

/// Desplazamiento periódico desde coordenadas explícitas `[x, y, z]` sin divisiones enteras.
#[inline(always)]
fn shift_coords(bx: &TwdBox, c: [usize; 3], delta: [isize; 3]) -> ([usize; 3], usize, C) {
    let mut nc = [0usize; 3];
    let mut tw = cx(1.0, 0.0);
    for a in 0..3 {
        let v = c[a] as isize + delta[a];
        let l = bx.dims[a] as isize;
        if v >= l {
            nc[a] = (v - l) as usize;
            tw *= bx.twist[a];
        } else if v < 0 {
            nc[a] = (v + l) as usize;
            tw *= bx.twist[a].conj();
        } else {
            nc[a] = v as usize;
        }
    }
    (nc, bx.idx(nc[0], nc[1], nc[2]), tw)
}

/// Vecino en una caja periódica `bx` al moverse `delta` con torsión de Bloch exacta.
#[inline(always)]
fn box_shift(bx: &TwdBox, i: usize, delta: [isize; 3]) -> (usize, C) {
    let (_, idx, tw) = shift_coords(bx, bx.coords(i), delta);
    (idx, tw)
}

/// Fase de Peierls exacta e índices de enlaces cúbicos recorridos por un camino de 1 o 2 pasos,
/// operando sobre coordenadas explícitas `[x, y, z]` sin divisiones enteras.
#[inline(always)]
fn path_peierls_and_links_coords(
    bx: &TwdBox,
    c0: [usize; 3],
    i: usize,
    path: [(usize, isize); 2],
    is_fcc: bool,
    a_links: &[f64],
    q: f64,
) -> (C, [(usize, f64); 2], usize) {
    let n = bx.n();
    let nsteps = if is_fcc { 2 } else { 1 };
    let mut cur_c = c0;
    let mut cur_site = i;
    let mut theta = 0.0;
    let mut touched = [(0usize, 0.0f64); 2];
    for (s, &(axis, sgn)) in path.iter().enumerate().take(nsteps) {
        let mut d = [0isize; 3];
        d[axis] = sgn;
        if sgn > 0 {
            let link_idx = axis * n + cur_site;
            if !a_links.is_empty() {
                theta += q * a_links[link_idx];
            }
            touched[s] = (link_idx, 1.0);
            let (next_c, next_site, _) = shift_coords(bx, cur_c, d);
            cur_c = next_c;
            cur_site = next_site;
        } else {
            let (prev_c, prev_site, _) = shift_coords(bx, cur_c, d);
            let link_idx = axis * n + prev_site;
            if !a_links.is_empty() {
                theta -= q * a_links[link_idx];
            }
            touched[s] = (link_idx, -1.0);
            cur_c = prev_c;
            cur_site = prev_site;
        }
    }
    (C::from_polar(1.0, theta), touched, nsteps)
}

/// Campo gauge U(1) de fondo sobre los enlaces cúbicos de una caja 3D.
#[derive(Clone, Copy)]
struct U1Gauge<'a> {
    a_links: &'a [f64],
    q: f64,
}

/// Conjunto de enlaces y compuertas precomputadas (S₂ y S₄ Yoshida–Suzuki) del circuito Iso-SC+FCC.
#[derive(Clone, Copy)]
struct IsoCircuit<'a> {
    specs: &'a [IsoBondSpec],
    gates_s2: &'a [G8],
    gates_w1: &'a [G8],
    gates_w0: &'a [G8],
}

/// Aplica una capa disjunta de compuertas locales de 2 sitios (paridad `par ∈ {0, 1}`) acumulando
/// exactamente la corriente de continuidad en los enlaces cúbicos U(1) recorridos.
fn apply_iso_layer(
    psi: &mut [C],
    bx: &TwdBox,
    spec: &IsoBondSpec,
    gate: &G8,
    path_b_par: (bool, usize),
    gauge: U1Gauge<'_>,
    mut cur: Option<&mut [f64]>,
) {
    let (use_path_b, p) = path_b_par;
    let U1Gauge { a_links, q } = gauge;
    let [lx, ly, lz] = bx.dims;
    let path = if use_path_b { spec.path_b } else { spec.path_a };
    let (sx, stx) = if spec.par_axis == 0 { (p, 2) } else { (0, 1) };
    let (sy, sty) = if spec.par_axis == 1 { (p, 2) } else { (0, 1) };
    let (sz, stz) = if spec.par_axis == 2 { (p, 2) } else { (0, 1) };
    let mut z = sz;
    while z < lz {
        let mut y = sy;
        while y < ly {
            let row = (z * ly + y) * lx;
            let mut x = sx;
            while x < lx {
                let i = row + x;
                let c = [x, y, z];
                let (_, k, tw) = shift_coords(bx, c, spec.delta);
                let (e_ph, touched, nsteps) =
                    path_peierls_and_links_coords(bx, c, i, path, spec.is_fcc, a_links, q);
                let mut v = [cx(0.0, 0.0); 8];
                for a in 0..4 {
                    v[a] = psi[4 * i + a];
                    v[4 + a] = psi[4 * k + a] * tw * e_ph.conj();
                }
                let before: f64 = (0..4).map(|a| psi[4 * k + a].norm_sqr()).sum();
                let mut w = [cx(0.0, 0.0); 8];
                for (wa, row_g) in w.iter_mut().zip(gate.iter()) {
                    let mut s = cx(0.0, 0.0);
                    for (&gab, &vb) in row_g.iter().zip(&v) {
                        s += gab * vb;
                    }
                    *wa = s;
                }
                let back = e_ph * tw.conj();
                for a in 0..4 {
                    psi[4 * i + a] = w[a];
                    psi[4 * k + a] = w[4 + a] * back;
                }
                if let Some(cu) = cur.as_deref_mut() {
                    let after: f64 = (0..4).map(|a| psi[4 * k + a].norm_sqr()).sum();
                    let dq = after - before;
                    for &(lidx, sgn) in touched.iter().take(nsteps) {
                        cu[lidx] += sgn * dq;
                    }
                }
                x += stx;
            }
            y += sty;
        }
        z += stz;
    }
}

/// Paso simétrico de Strang S₂(τ) en espacio real 3D con compuertas estrictamente locales de 2 sitios
/// (18 capas + masa local + 18 capas en orden inverso, promediando caminos L_A y L_B en FCC).
fn iso_strang_s2_step(
    psi: &mut [C],
    bx: &TwdBox,
    specs: &[IsoBondSpec],
    gates_half: &[G8],
    mass_tau: (f64, f64),
    gauge: U1Gauge<'_>,
    mut cur: Option<&mut [f64]>,
) {
    let (mass, tau) = mass_tau;
    // Primera mitad: 9 enlaces × 2 paridades (FCC usa camino L_A en ida y L_B en vuelta ⇒ simétrico!)
    for (idx, sp) in specs.iter().enumerate() {
        apply_iso_layer(psi, bx, sp, &gates_half[idx], (false, 0), gauge, cur.as_deref_mut());
        apply_iso_layer(psi, bx, sp, &gates_half[idx], (false, 1), gauge, cur.as_deref_mut());
    }
    // Compuerta local diagonal exp(−i τ m β) (el término +3rβ ya vive dentro de los 3 enlaces SC!)
    if mass != 0.0 {
        let w = tau * mass;
        let e_pos = C::from_polar(1.0, -w);
        let e_neg = C::from_polar(1.0, w);
        let n = bx.n();
        for i in 0..n {
            psi[4 * i] *= e_pos;
            psi[4 * i + 1] *= e_pos;
            psi[4 * i + 2] *= e_neg;
            psi[4 * i + 3] *= e_neg;
        }
    }
    // Segunda mitad en orden inverso (y camino L_B para enlaces FCC)
    for (idx, sp) in specs.iter().enumerate().rev() {
        apply_iso_layer(psi, bx, sp, &gates_half[idx], (true, 1), gauge, cur.as_deref_mut());
        apply_iso_layer(psi, bx, sp, &gates_half[idx], (true, 0), gauge, cur.as_deref_mut());
    }
}

/// Paso palindrómico de 4.º orden de Yoshida–Suzuki S₄(dt) = S₂(w₁ dt) S₂(w₀ dt) S₂(w₁ dt),
/// estrictamente unitario, estrictamente local en compuertas de 2 sitios y exacto en ley de Gauss!
fn iso_suzuki_s4_step(
    psi: &mut [C],
    bx: &TwdBox,
    circ: &IsoCircuit<'_>,
    mass_dt: (f64, f64),
    gauge: U1Gauge<'_>,
    mut cur: Option<&mut [f64]>,
) {
    let (mass, dt) = mass_dt;
    let w1 = 1.0 / (2.0 - 2.0f64.cbrt());
    let w0 = 1.0 - 2.0 * w1;
    iso_strang_s2_step(psi, bx, circ.specs, circ.gates_w1, (mass, w1 * dt), gauge, cur.as_deref_mut());
    iso_strang_s2_step(psi, bx, circ.specs, circ.gates_w0, (mass, w0 * dt), gauge, cur.as_deref_mut());
    iso_strang_s2_step(psi, bx, circ.specs, circ.gates_w1, (mass, w1 * dt), gauge, cur);
}

/// Cuasi-energía exacta ω(k) de la red infinita del circuito real de compuertas locales de 2 sitios
/// (S₂ o S₄) obtenida por teorema de Bloch en la supercelda 2×2×2 (matriz unitaria exacta 32×32).
fn brickwall_exact_omega(circ: &IsoCircuit<'_>, use_s4: bool, dt: f64, k: [f64; 3]) -> f64 {
    let bx = TwdBox {
        dims: [2, 2, 2],
        twist: [
            C::from_polar(1.0, 2.0 * k[0]),
            C::from_polar(1.0, 2.0 * k[1]),
            C::from_polar(1.0, 2.0 * k[2]),
        ],
    };
    let dim = 32usize;
    let mut u = vec![cx(0.0, 0.0); dim * dim];
    let mut col = vec![cx(0.0, 0.0); dim];
    let no_gauge = U1Gauge { a_links: &[], q: 0.0 };
    for j in 0..dim {
        col.fill(cx(0.0, 0.0));
        col[j] = cx(1.0, 0.0);
        if use_s4 {
            iso_suzuki_s4_step(&mut col, &bx, circ, (0.0, dt), no_gauge, None);
        } else {
            iso_strang_s2_step(&mut col, &bx, circ.specs, circ.gates_s2, (0.0, dt), no_gauge, None);
        }
        for i in 0..dim {
            u[i * dim + j] = col[i];
        }
    }
    let res = eig(u, dim);
    // Proyectamos sobre el subespacio de onda plana e^{i k·x} para elegir la rama física k (no doblada)
    let mut pw = [cx(0.0, 0.0); 8];
    for (s, slot) in pw.iter_mut().enumerate() {
        let c = bx.coords(s);
        let ph = k[0] * c[0] as f64 + k[1] * c[1] as f64 + k[2] * c[2] as f64;
        *slot = C::from_polar(1.0 / (8.0f64).sqrt(), ph);
    }
    if !res.values.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return f64::NAN;
    }
    let mut best_ov = -1.0;
    let mut best_om = f64::NAN;
    for col_idx in 0..dim {
        let v = &res.vectors[col_idx];
        let lam = res.values[col_idx];
        // Mapear el modo Floquet π exacto (−1 ± 0i) de forma determinista a +π sin descartarlo por ruido de signo.
        let theta = if lam.re < 0.0 && lam.im.abs() <= 1e-15 * lam.re.abs().max(1.0) {
            std::f64::consts::PI
        } else {
            (-lam.im).atan2(lam.re)
        };
        if !theta.is_finite() || theta <= 0.0 {
            continue;
        }
        let mut ov = 0.0;
        for sp in 0..4 {
            let mut amp = cx(0.0, 0.0);
            for s in 0..8 {
                amp += pw[s].conj() * v[4 * s + sp];
            }
            ov += amp.norm_sqr();
        }
        if !ov.is_finite() {
            return f64::NAN;
        }
        if ov > best_ov {
            best_ov = ov;
            best_om = theta / dt;
        }
    }
    best_om
}

/// Paso dinámico de Maxwell en 3D (Störmer–Verlet / salto de rana simétrico de 2.º orden con c = 1,
/// paso `dt` dividido en `sub` subpasos) con bucle `(z, y, x)` sin divisiones enteras y búfer `curl_b`
/// reutilizable (0 asignaciones por llamada en bucles calientes). Exactamente simpléctico y reversible.
pub(crate) fn maxwell_3d_substeps_scratch(
    bx: &TwdBox,
    a_links: &mut [f64],
    e_links: &mut [f64],
    dt: f64,
    sub: usize,
    curl_b: &mut Vec<f64>,
) {
    if sub == 0 {
        return;
    }
    let n = bx.n();
    if n == 0 || a_links.len() < 3 * n || e_links.len() < 3 * n {
        return;
    }
    let [lx, ly, lz] = bx.dims;
    let lxy = lx * ly;
    let h = dt / sub as f64;
    if curl_b.len() != 3 * n {
        curl_b.resize(3 * n, 0.0);
    }
    let compute_curl_b = |a_arr: &[f64], out: &mut [f64]| {
        out[..3 * n].fill(0.0);
        let ax = &a_arr[0..n];
        let ay = &a_arr[n..2 * n];
        let az = &a_arr[2 * n..3 * n];
        let (ox, rest) = out[..3 * n].split_at_mut(n);
        let (oy, oz) = rest.split_at_mut(n);
        for z in 0..lz {
            let z0 = z * lxy;
            let zp = if z + 1 == lz { 0 } else { z + 1 } * lxy;
            for y in 0..ly {
                let y0 = y * lx;
                let yp = if y + 1 == ly { 0 } else { y + 1 } * lx;
                let row = z0 + y0;
                let row_yp = z0 + yp;
                let row_zp = zp + y0;
                for x in 0..lx {
                    let xp = if x + 1 == lx { 0 } else { x + 1 };
                    let i = row + x;
                    let ix = row + xp;
                    let iy = row_yp + x;
                    let iz = row_zp + x;

                    // Plaqueta XY: F_{01}(i) = A_x(i) + A_y(i+x) − A_x(i+y) − A_y(i)
                    let fxy = ax[i] + ay[ix] - ax[iy] - ay[i];
                    ox[i] += fxy;
                    ox[iy] -= fxy;
                    oy[i] -= fxy;
                    oy[ix] += fxy;

                    // Plaqueta XZ: F_{02}(i) = A_x(i) + A_z(i+x) − A_x(i+z) − A_z(i)
                    let fxz = ax[i] + az[ix] - ax[iz] - az[i];
                    ox[i] += fxz;
                    ox[iz] -= fxz;
                    oz[i] -= fxz;
                    oz[ix] += fxz;

                    // Plaqueta YZ: F_{12}(i) = A_y(i) + A_z(i+y) − A_y(i+z) − A_z(i)
                    let fyz = ay[i] + az[iy] - ay[iz] - az[i];
                    oy[i] += fyz;
                    oy[iz] -= fyz;
                    oz[i] -= fyz;
                    oz[iy] += fyz;
                }
            }
        }
    };
    // Kick inicial de medio paso + sub pasos (drift h + kick combinado h o h/2 final)
    compute_curl_b(a_links, curl_b);
    for (ev, &cb) in e_links.iter_mut().zip(curl_b.iter()) {
        *ev += 0.5 * h * cb;
    }
    for s in 0..sub {
        for (av, &ev) in a_links.iter_mut().zip(e_links.iter()) {
            *av -= h * ev;
        }
        compute_curl_b(a_links, curl_b);
        let k_step = if s + 1 < sub { h } else { 0.5 * h };
        for (ev, &cb) in e_links.iter_mut().zip(curl_b.iter()) {
            *ev += k_step * cb;
        }
    }
}

#[cfg(test)]
pub(crate) fn maxwell_3d_substeps_reference(bx: &TwdBox, a_links: &mut [f64], e_links: &mut [f64], dt: f64, sub: usize) {
    if sub == 0 {
        return;
    }
    let n = bx.n();
    let h = dt / sub as f64;
    let mut curl_b = vec![0.0; 3 * n];
    let compute_curl_b = |a_arr: &[f64], out: &mut [f64]| {
        for i in 0..n {
            for a in 0..3 {
                let mut sum = 0.0;
                for b in 0..3 {
                    if b == a {
                        continue;
                    }
                    let mut da = [0isize; 3];
                    da[a] = 1;
                    let mut db = [0isize; 3];
                    db[b] = 1;
                    let mut dmb = [0isize; 3];
                    dmb[b] = -1;
                    let ip_a = box_shift(bx, i, da).0;
                    let ip_b = box_shift(bx, i, db).0;
                    let im_b = box_shift(bx, i, dmb).0;
                    let im_b_pa = box_shift(bx, im_b, da).0;
                    let f_pos = a_arr[a * n + i] + a_arr[b * n + ip_a] - a_arr[a * n + ip_b] - a_arr[b * n + i];
                    let f_neg = a_arr[a * n + im_b] + a_arr[b * n + im_b_pa] - a_arr[a * n + i] - a_arr[b * n + im_b];
                    sum += f_pos - f_neg;
                }
                out[a * n + i] = sum;
            }
        }
    };
    compute_curl_b(a_links, &mut curl_b);
    for (ev, &cb) in e_links.iter_mut().zip(&curl_b) {
        *ev += 0.5 * h * cb;
    }
    for s in 0..sub {
        for (av, &ev) in a_links.iter_mut().zip(e_links.iter()) {
            *av -= h * ev;
        }
        compute_curl_b(a_links, &mut curl_b);
        let k_step = if s + 1 < sub { h } else { 0.5 * h };
        for (ev, &cb) in e_links.iter_mut().zip(&curl_b) {
            *ev += k_step * cb;
        }
    }
}

/// Fotón real escalonado Yee-4 de orden n = 4 (sin dobladores, Gauss exacta, matriz dinámica 3×3
/// D_{ab} = α_a α_b (|q|² δ_{ab} − q_a q_b) con α_a = √M_a · K_a y q_a = K_a · 2 sin(k_a/2))
/// integrado con Yoshida–Suzuki de 4.º orden (paso dt = 0,25 ⇒ cos(ω dt) exacto hasta O(k⁶)).
fn yee4_photon_omega(k: [f64; 3], dt: f64) -> f64 {
    let mut alpha = [0.0f64; 3];
    let mut qv = [0.0f64; 3];
    for ax in 0..3 {
        let s = (0.5 * k[ax]).sin();
        let u = (1.0 / 6.0) * s * s;
        let kop = 1.0 + u;
        let mop = 1.0 - 2.0 * u + 3.0 * u * u;
        alpha[ax] = mop.sqrt() * kop;
        qv[ax] = kop * 2.0 * s;
    }
    let q2 = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2];
    let mut dmat = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            dmat[a][b] = alpha[a] * alpha[b] * if a == b { q2 - qv[a] * qv[a] } else { -qv[a] * qv[b] };
        }
    }
    // det(D) = 0 por el modo puro gauge ⇒ autovalores físicos son las dos raíces de λ² − tr·λ + c₂ = 0
    let tr = dmat[0][0] + dmat[1][1] + dmat[2][2];
    let c2 = (dmat[0][0] * dmat[1][1] - dmat[0][1] * dmat[1][0])
        + (dmat[0][0] * dmat[2][2] - dmat[0][2] * dmat[2][0])
        + (dmat[1][1] * dmat[2][2] - dmat[1][2] * dmat[2][1]);
    let disc = (tr * tr - 4.0 * c2).max(0.0).sqrt();
    let d = (0.5 * (tr - disc)).max(0.0).sqrt();
    // Monodromía exacta 2×2 de Yoshida–Suzuki S₄ para el oscilador armónico (E, B) con frecuencia d:
    // S₂(τ) = [[1 − τ²d²/2, −τ d], [τ d (1 − τ²d²/4), 1 − τ²d²/2]] (traza = 2 − τ²d², det = 1)
    let s2 = |tau: f64| -> [[f64; 2]; 2] {
        let x = tau * d;
        let x2 = x * x;
        [[1.0 - 0.5 * x2, -x], [x * (1.0 - 0.25 * x2), 1.0 - 0.5 * x2]]
    };
    let mul2 = |a: [[f64; 2]; 2], b: [[f64; 2]; 2]| -> [[f64; 2]; 2] {
        [
            [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
            [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
        ]
    };
    let w1 = 1.0 / (2.0 - 2.0f64.cbrt());
    let w0 = 1.0 - 2.0 * w1;
    let m1 = s2(w1 * dt);
    let m0 = s2(w0 * dt);
    let m = mul2(m1, mul2(m0, m1));
    let half_tr = (0.5 * (m[0][0] + m[1][1])).clamp(-1.0, 1.0);
    half_tr.acos() / dt
}

/// Dispersión de fotones publicados para la auditoría unificada:
///   0: Mlodinow & Brun (PRD 112, 074513, 2025) — R_z R_y R_x (orden fijo, 6c)
///   1: Bisio, D'Ariano & Perinotti (Ann. Phys. 368, 177, 2016) — compuesto BCC (orden fijo)
///   2: Eon, Di Molfetta, Magnifico & Arrighi (Quantum 7, 1179, 2023) — QED split-step orden fijo
///   3: Eon et al. (2023) — versión palindrómica (CPT-par, n = 2)
///   4: Nuevo Fotón Yee-4 S₄ (escalonado, cero birrefringencia, cero dobladores, orden n = 4!)
fn published_photon_omega(model: usize, k: [f64; 3]) -> f64 {
    let (kx, ky, kz) = (k[0], k[1], k[2]);
    match model {
        0 => {
            // Mlodinow & Brun (PRD 112, 074513, 2025): rotación 6c SO(3) de orden fijo R_z R_y R_x
            crate::util::acos_mlodinow_brun(k)
        }
        2 => {
            // Eon, Di Molfetta, Magnifico & Arrighi (Quantum 7, 1179, 2023): QCA QED split-step 3D
            // de orden fijo U_z(k_z/2) U_y(k_y/2) U_x(k_x/2) en SU(2); comparte asimetría CPT-impar
            // O(k_x k_y k_z / |k|) pero con dispersión O(k²) distinta y doblador en (π, π, π).
            2.0 * crate::util::acos_sc_fixed(0.5 * kx, 0.5 * ky, 0.5 * kz)
        }
        1 => {
            // BCC compuesto: helper canónico compartido con studies y noncubic_pheno
            crate::util::omega_bcc_fixed(k)
        }
        3 => {
            // Eon et al. palindrómico: salto de rana cúbico SC (sin dobladores, CPT-par, anisótropo O(k²))
            let s2 = (0.5 * kx).sin().powi(2) + (0.5 * ky).sin().powi(2) + (0.5 * kz).sin().powi(2);
            let dt = 0.5;
            (dt * s2.sqrt()).clamp(0.0, 1.0).asin() * (2.0 / dt)
        }
        _ => yee4_photon_omega(k, 0.25),
    }
}

/// 10 direcciones unitarias 3D (ejes, diagonales de cara/cuerpo y 3 direcciones oblicuas a precisión f64).
fn iso_unit_dirs() -> [[f64; 3]; 10] {
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    let s3 = 1.0 / 3.0f64.sqrt();
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [s2, s2, 0.0],
        [s2, 0.0, s2],
        [0.0, s2, s2],
        [s3, s3, s3],
        [0.85, 0.40, (1.0f64 - 0.85 * 0.85 - 0.40 * 0.40).sqrt()],
        [0.25, 0.90, (1.0f64 - 0.25 * 0.25 - 0.90 * 0.90).sqrt()],
        [0.50, 0.30, (1.0f64 - 0.50 * 0.50 - 0.30 * 0.30).sqrt()],
    ]
}

/// Arnes común de verificación 3D en espacio real (malla periódica 6³):
/// acopla el circuito fermiónico local `Iso-SC+FCC S₄` con un evolucionador Maxwell/Yee-4 U(1),
/// comprobando unitariedad (`norm_drift`), ley de Gauss exacta (`gauss_res`) e invariancia gauge
/// local `χ(x)` sobre densidades (`gauge_dens_err`) y enlaces eléctricos (`gauge_e_err`).
fn run_iso_u1_6cubed_harness<F>(
    circ: &IsoCircuit<'_>,
    dt: f64,
    seed: u64,
    a_amp: f64,
    mut step_em: F,
) -> [f64; 4]
where
    F: FnMut(&TwdBox, &mut [f64], &mut [f64], f64),
{
    let bx = TwdBox { dims: [6, 6, 6], twist: [cx(1.0, 0.0); 3] };
    let n = bx.n();
    let q_ch = 0.45f64;
    let mut rng = SplitMix64::new(seed);
    let mut psi: Vec<C> = (0..(4 * n))
        .map(|_| cx(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
        .collect();
    let nrm0 = psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    for z in &mut psi {
        *z /= nrm0;
    }
    let mut a_links: Vec<f64> = (0..(3 * n)).map(|_| a_amp * (rng.next_f64() - 0.5)).collect();
    let mut rho0 = vec![0.0; n];
    let mut rho_mean = 0.0;
    for i in 0..n {
        rho0[i] = (0..4).map(|sp| psi[4 * i + sp].norm_sqr()).sum();
        rho_mean += rho0[i];
    }
    rho_mean /= n as f64;
    // Relajación de Jacobi amortiguada (ω = 0,75 elimina el modo tablero en 6³): −∇²Φ = q(ρ − ρ̄)
    let mut phi = vec![0.0; n];
    let mut phi_new = vec![0.0; n];
    for _ in 0..420 {
        for i in 0..n {
            let mut sum = 0.0;
            for a in 0..3 {
                let mut dp = [0isize; 3];
                dp[a] = 1;
                let mut dm = [0isize; 3];
                dm[a] = -1;
                sum += phi[box_shift(&bx, i, dp).0] + phi[box_shift(&bx, i, dm).0];
            }
            phi_new[i] = 0.25 * phi[i] + 0.75 * (sum + q_ch * (rho0[i] - rho_mean)) / 6.0;
        }
        std::mem::swap(&mut phi, &mut phi_new);
    }
    let mut e_links = vec![0.0; 3 * n];
    for i in 0..n {
        for a in 0..3 {
            let mut dp = [0isize; 3];
            dp[a] = 1;
            e_links[a * n + i] = phi[i] - phi[box_shift(&bx, i, dp).0];
        }
    }

    // Copia transformada bajo gauge aleatorio local χ(x)
    let chi: Vec<f64> = (0..n).map(|_| 2.0 * PI * rng.next_f64()).collect();
    let mut psi_g = psi.clone();
    for i in 0..n {
        let ph = C::from_polar(1.0, chi[i]);
        for sp in 0..4 {
            psi_g[4 * i + sp] *= ph;
        }
    }
    let mut a_g = a_links.clone();
    for i in 0..n {
        for a in 0..3 {
            let mut dp = [0isize; 3];
            dp[a] = 1;
            a_g[a * n + i] += (chi[box_shift(&bx, i, dp).0] - chi[i]) / q_ch;
        }
    }
    let mut e_g = e_links.clone();

    let mut cur = vec![0.0; 3 * n];
    let mut cur_g = vec![0.0; 3 * n];
    for _ in 0..6 {
        cur.fill(0.0);
        iso_suzuki_s4_step(&mut psi, &bx, circ, (0.1, dt), U1Gauge { a_links: &a_links, q: q_ch }, Some(&mut cur));
        for (ev, &cv) in e_links.iter_mut().zip(&cur) {
            *ev -= q_ch * cv;
        }
        step_em(&bx, &mut a_links, &mut e_links, dt);

        cur_g.fill(0.0);
        iso_suzuki_s4_step(&mut psi_g, &bx, circ, (0.1, dt), U1Gauge { a_links: &a_g, q: q_ch }, Some(&mut cur_g));
        for (ev, &cv) in e_g.iter_mut().zip(&cur_g) {
            *ev -= q_ch * cv;
        }
        step_em(&bx, &mut a_g, &mut e_g, dt);
    }

    let norm_drift = (psi.iter().map(|z| z.norm_sqr()).sum::<f64>() - 1.0).abs();
    let mut gauss_res = 0.0f64;
    let mut gauge_dens_err = 0.0f64;
    for i in 0..n {
        let mut div = 0.0;
        for a in 0..3 {
            let mut dm = [0isize; 3];
            dm[a] = -1;
            div += e_links[a * n + i] - e_links[a * n + box_shift(&bx, i, dm).0];
        }
        let r1: f64 = (0..4).map(|sp| psi[4 * i + sp].norm_sqr()).sum();
        let r2: f64 = (0..4).map(|sp| psi_g[4 * i + sp].norm_sqr()).sum();
        gauss_res = crate::util::max_propagating_nan(gauss_res, (div - q_ch * (r1 - rho_mean)).abs());
        gauge_dens_err = crate::util::max_propagating_nan(gauge_dens_err, (r1 - r2).abs());
    }
    let mut gauge_e_err = 0.0f64;
    for (&el, &eg) in e_links.iter().zip(&e_g) {
        gauge_e_err = crate::util::max_propagating_nan(gauge_e_err, (el - eg).abs());
    }
    [norm_drift, gauss_res, gauge_dens_err, gauge_e_err]
}

/// Ejecuta la verificación completa de la **Vía A**:
/// 1. Circuito estrictamente local en espacio real 3D (6³) del QCA Iso-SC+FCC Wilson–Dirac (r = 2/√3):
///    - Conservación exacta de norma (unitariedad),
///    - Invariancia gauge U(1) exacta ante transformación aleatoria local χ(x),
///    - Conservación exacta de la ley de Gauss con campo electromagnético de Maxwell dinámico!
/// 2. Comparación espectral exacta (Bloch 32×32 en supercelda 2×2×2) entre:
///    - Circuito local S₂ (Strang 2.º orden): muestra que el error de Trotter O(dt² k²) arruina n = 4!
///    - Circuito local S₄ (Yoshida–Suzuki 4.º orden): RESTAURA n = 4 exacto en espacio real!
/// 3. Auditoría de 5 modelos fotónicos 3+1D (Mlodinow–Brun 2025, Bisio et al. 2016, Eon et al. 2023
///    fijo y palindrómico, y el nuevo Fotón escalonado Yee-4 S₄ con orden n = 4 y cero dobladores).
pub fn run_via_a_realspace_n4_qca(dt: f64) -> Vec<f64> {
    let dt = clamp_finite(dt, 0.10, 0.35, 0.25);
    let r_opt = 2.0 / 3.0f64.sqrt();
    let specs = build_iso_bonds(r_opt);
    let w1 = 1.0 / (2.0 - 2.0f64.cbrt());
    let w0 = 1.0 - 2.0 * w1;
    let gates_s2: Vec<G8> = specs
        .iter()
        .map(|s| bond_gate_from_m(&s.m_mat, if s.is_fcc { 0.0 } else { r_opt }, 0.5 * dt))
        .collect();
    let gates_w1: Vec<G8> = specs
        .iter()
        .map(|s| bond_gate_from_m(&s.m_mat, if s.is_fcc { 0.0 } else { r_opt }, 0.5 * w1 * dt))
        .collect();
    let gates_w0: Vec<G8> = specs
        .iter()
        .map(|s| bond_gate_from_m(&s.m_mat, if s.is_fcc { 0.0 } else { r_opt }, 0.5 * w0 * dt))
        .collect();

    // --- Parte 1: Espacio real 3D (6³ = 216 celdas) con U(1) dinámico y ley de Gauss exacta ---
    let circ = IsoCircuit { specs: &specs, gates_s2: &gates_s2, gates_w1: &gates_w1, gates_w0: &gates_w0 };
    let mut curl_sc = vec![0.0; 3 * 6 * 6 * 6];
    let [norm_drift, gauss_res, gauge_dens_err, gauge_e_err] =
        run_iso_u1_6cubed_harness(&circ, dt, 0x18A0_4404, 0.3, |bx, a, e, dt_s| {
            maxwell_3d_substeps_scratch(bx, a, e, dt_s, 4, &mut curl_sc);
        });

    // --- Parte 2: Espectro exacto del circuito local en espacio real (S₂ vs S₄ en supercelda 2×2×2) ---
    // Evaluamos en dos momentos (k₁ = 0,03, k₂ = 0,06) para separar de forma exacta:
    //   c_eff(n̂) = velocidad de la luz infrarroja (k → 0), donde S₂ desvía O(dt²) y S₄ solo O(dt⁴),
    //   A₂(n̂)    = coeficiente de dispersión O(k²) alrededor de c_eff!
    let dirs = iso_unit_dirs();
    let k1 = 0.03;
    let k2 = 0.06;
    let dk2 = k2 * k2 - k1 * k1;
    let eval_circuit = |use_s4: bool| -> (f64, f64, f64, f64) {
        let mut a2_mn = f64::INFINITY;
        let mut a2_mx = f64::NEG_INFINITY;
        let mut a2_sum = 0.0;
        let mut dc_max = 0.0f64;
        for &d in &dirs {
            let v1 = brickwall_exact_omega(&circ, use_s4, dt, [k1 * d[0], k1 * d[1], k1 * d[2]]) / k1;
            let v2 = brickwall_exact_omega(&circ, use_s4, dt, [k2 * d[0], k2 * d[1], k2 * d[2]]) / k2;
            let c_eff = (k2 * k2 * v1 - k1 * k1 * v2) / dk2;
            let a2 = (v2 - v1) / (c_eff * dk2);
            dc_max = crate::util::max_propagating_nan(dc_max, (c_eff - 1.0).abs());
            if !a2.is_finite() {
                a2_mn = f64::NAN;
                a2_mx = f64::NAN;
            } else {
                if a2 < a2_mn {
                    a2_mn = a2;
                }
                if a2 > a2_mx {
                    a2_mx = a2;
                }
            }
            a2_sum += a2;
        }
        let kt = [0.21, 0.13, 0.07];
        let asym = (brickwall_exact_omega(&circ, use_s4, dt, kt)
            - brickwall_exact_omega(&circ, use_s4, dt, [-kt[0], -kt[1], -kt[2]]))
        .abs();
        (a2_mx - a2_mn, a2_sum / dirs.len() as f64, asym, dc_max)
    };
    let (s2_a2_spr, s2_a2_mean, s2_asym, s2_dc) = eval_circuit(false);
    let (s4_a2_spr, s4_a2_mean, s4_asym, s4_dc) = eval_circuit(true);
    let k_eval = 0.05;

    // Hueco de dobladores del circuito S₄ en los 7 vértices de borde de la zona de Brillouin
    let corners = [
        [PI, 0.0, 0.0],
        [0.0, PI, 0.0],
        [0.0, 0.0, PI],
        [PI, PI, 0.0],
        [PI, 0.0, PI],
        [0.0, PI, PI],
        [PI, PI, PI],
    ];
    let mut s4_corner_min = f64::INFINITY;
    for c in corners {
        let om = brickwall_exact_omega(&circ, true, dt, c);
        s4_corner_min = crate::util::min_propagating_nan(s4_corner_min, om);
    }

    // --- Parte 3: Auditoría de los 5 modelos fotónicos 3+1D ---
    // Por cada modelo: [cpt_asym, a2_spread, a2_mean, edge_gap_min, pass_n4]
    let mut phot_rows = Vec::with_capacity(5 * 5);
    let kt = [0.21, 0.13, 0.07];
    for m in 0..5usize {
        let asym = (published_photon_omega(m, kt) - published_photon_omega(m, [-kt[0], -kt[1], -kt[2]])).abs();
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        let mut sum = 0.0;
        for &d in &dirs {
            let om = 0.5
                * (published_photon_omega(m, [k_eval * d[0], k_eval * d[1], k_eval * d[2]])
                    + published_photon_omega(m, [-k_eval * d[0], -k_eval * d[1], -k_eval * d[2]]));
            let a2 = (om / k_eval - 1.0) / (k_eval * k_eval);
            mn = crate::util::min_propagating_nan(mn, a2);
            mx = crate::util::max_propagating_nan_ord(mx, a2);
            sum += a2;
        }
        let mut gap = f64::INFINITY;
        for c in corners {
            gap = crate::util::min_propagating_nan(gap, published_photon_omega(m, c));
        }
        let spr = mx - mn;
        let mean = sum / dirs.len() as f64;
        let pass_n4 = if asym < 1e-12 && spr < 5e-4 && mean.abs() < 5e-4 && gap > 1.0 { 1.0 } else { 0.0 };
        phot_rows.extend_from_slice(&[asym, spr, mean, gap, pass_n4]);
    }

    // Salida:
    // [0..11]: norm_drift, gauss_res, gauge_dens_err, gauge_e_err,
    //          s2_a2_spr, s2_a2_mean, s2_asym,
    //          s4_a2_spr, s4_a2_mean, s4_asym, s4_corner_min, 5.0 (n_photons)
    // [12..37]: 5 × [asym, a2_spr, a2_mean, corner_gap, pass_n4]
    // [37..39]: s2_dc, s4_dc (renormalización de la velocidad de la luz |c_eff − 1| en k → 0)
    let mut out = vec![
        norm_drift,
        gauss_res,
        gauge_dens_err,
        gauge_e_err,
        s2_a2_spr,
        s2_a2_mean,
        s2_asym,
        s4_a2_spr,
        s4_a2_mean,
        s4_asym,
        s4_corner_min,
        5.0,
    ];
    out.extend_from_slice(&phot_rows);
    out.push(s2_dc);
    out.push(s4_dc);
    out
}

/// Fase 19 (Vía A — Extensión quiral 4+1D): incrusta el núcleo isotrópico SC+FCC y el núcleo de
/// cuarto orden Symanzik-4 dentro de la losa finita abierta 4+1D de **Kaplan y Sen (PRL 2024)**
/// comparando tres hamiltonianos quirales de frontera (L_s sitios en la 4.ª dimensión espacial):
/// - Modelo 0: Kaplan–Sen cúbico estándar S_a = sin k_a (anisótropo O(k²), spread(A₂) ≈ 0,111),
/// - Modelo 1: Kaplan–Sen isotrópico SC+FCC S_a = ⅓ sin k_a (1 + cos k_b + cos k_c)
///   (anula la anisotropía direccional O(k²) en >200×, spread(A₂) < 10⁻⁴),
/// - Modelo 2: Kaplan–Sen Symanzik-4 S_a = (4/3) sin k_a − (1/6) sin(2 k_a)
///   (anula TANTO spread(A₂) COMO ⟨A₂⟩: cono de Weyl quiral de orden n = 4 exacto!).
///
/// En los tres modelos verifica además: (i) quiralidad ⟨γ⁵⟩_L > +0,99 en la frontera s = 0,
/// (ii) ausencia total de los 7 dobladores en los vértices BZ (hueco > 1,3), y
/// (iii) cancelación exacta entre fronteras opuestas ⟨γ⁵⟩_L + ⟨γ⁵⟩_R = 0 (Golterman–Shamir 2025).
pub fn run_via_a_chiral_kaplan_sen_n4(l_slab: usize, m_bulk: f64) -> Vec<f64> {
    let l = l_slab.clamp(10, 16);
    let m = clamp_finite(m_bulk, 0.35, 0.70, 0.55);

    let kernel_s = |model: usize, k: [f64; 3]| -> [f64; 3] {
        match model {
            0 => [k[0].sin(), k[1].sin(), k[2].sin()],
            1 => [
                (k[0].sin() * (1.0 + k[1].cos() + k[2].cos())) / 3.0,
                (k[1].sin() * (1.0 + k[0].cos() + k[2].cos())) / 3.0,
                (k[2].sin() * (1.0 + k[0].cos() + k[1].cos())) / 3.0,
            ],
            _ => [
                (4.0 / 3.0) * k[0].sin() - (1.0 / 6.0) * (2.0 * k[0]).sin(),
                (4.0 / 3.0) * k[1].sin() - (1.0 / 6.0) * (2.0 * k[1]).sin(),
                (4.0 / 3.0) * k[2].sin() - (1.0 / 6.0) * (2.0 * k[2]).sin(),
            ],
        }
    };

    let build_and_diag = |model: usize, k: [f64; 3]| -> (Vec<f64>, Vec<C>) {
        crate::noncubic_pheno::kaplan_sen_slab_eig(l, m, k, kernel_s(model, k))
    };

    let dirs = iso_unit_dirs();
    let corners = [
        [PI, 0.0, 0.0],
        [0.0, PI, 0.0],
        [0.0, 0.0, PI],
        [PI, PI, 0.0],
        [PI, 0.0, PI],
        [0.0, PI, PI],
        [PI, PI, PI],
    ];
    let k_eval = 0.08f64;

    // 3 modelos × 7 campos: [chi_left, chi_right, net_chiral, a2_spread, a2_mean, corner_gap, tier_flag]
    // Paralelizar las 3 × (1 + 10 + 7) = 54 diagonalizaciones 56×56 independientes manteniendo orden determinista.
    #[derive(Clone, Copy)]
    enum ChiralJob {
        Edge(usize),
        Dir(usize, [f64; 3]),
        Corner(usize, [f64; 3]),
    }
    let mut jobs = Vec::with_capacity(3 * (1 + dirs.len() + corners.len()));
    for model in 0..3usize {
        jobs.push(ChiralJob::Edge(model));
        for &d in &dirs {
            jobs.push(ChiralJob::Dir(model, d));
        }
        for c in corners {
            jobs.push(ChiralJob::Corner(model, c));
        }
    }
    let results: Vec<(f64, f64)> = crate::util::par_map(&jobs, |&job| match job {
        ChiralJob::Edge(model) => {
            let (ev0, vec0) = build_and_diag(model, [k_eval, 0.0, 0.0]);
            let edge = crate::noncubic_pheno::kaplan_sen_edge_modes(&ev0, &vec0, l);
            (edge.chi_left, edge.chi_right)
        }
        ChiralJob::Dir(model, d) => {
            let (ev, _) = build_and_diag(model, [k_eval * d[0], k_eval * d[1], k_eval * d[2]]);
            let om = ev.iter().map(|v| v.abs()).fold(f64::INFINITY, crate::util::min_propagating_nan);
            ((om / k_eval - 1.0) / (k_eval * k_eval), 0.0)
        }
        ChiralJob::Corner(model, c) => {
            let (evc, _) = build_and_diag(model, c);
            let gmin = evc.iter().map(|v| v.abs()).fold(f64::INFINITY, crate::util::min_propagating_nan);
            (gmin, 0.0)
        }
    });
    let stride = 1 + dirs.len() + corners.len();
    let mut out = Vec::with_capacity(21);
    for model in 0..3usize {
        let base = model * stride;
        let (chi_l, chi_r) = results[base];
        let net_chi = chi_l + chi_r;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        let mut sum = 0.0;
        for j in 0..dirs.len() {
            let a2 = results[base + 1 + j].0;
            mn = crate::util::min_propagating_nan(mn, a2);
            mx = crate::util::max_propagating_nan_ord(mx, a2);
            sum += a2;
        }
        let a2_spr = mx - mn;
        let a2_mean = sum / dirs.len() as f64;
        let mut corner_gap = f64::INFINITY;
        for j in 0..corners.len() {
            corner_gap = crate::util::min_propagating_nan(corner_gap, results[base + 1 + dirs.len() + j].0);
        }
        let tier = if chi_l > 0.99 && net_chi.abs() < 1e-3 && corner_gap > 1.2 && a2_spr < 1e-3 && a2_mean.abs() < 1e-3 {
            2.0 // n = 4 completo (isotropía + cancelación de ⟨A₂⟩)
        } else if chi_l > 0.99 && net_chi.abs() < 1e-3 && corner_gap > 1.2 && a2_spr < 1e-3 {
            1.0 // isotropía direccional O(k²) exacta
        } else {
            0.0 // anisótropo O(k²)
        };
        out.extend_from_slice(&[chi_l, chi_r, net_chi, a2_spr, a2_mean, corner_gap, tier]);
    }
    out
}

/// Búferes reutilizables del integrador `Yee-4` para evitar asignaciones de heap en cada subpaso.
struct Yee4Scratch {
    f_ab: Vec<f64>,
    t1: Vec<f64>,
    w_ab: Vec<f64>,
    t2: Vec<f64>,
    g_plaq: [Vec<f64>; 3],
    force: Vec<f64>,
    u1: Vec<f64>,
    me: Vec<f64>,
}

impl Yee4Scratch {
    fn new(n: usize) -> Self {
        Self {
            f_ab: vec![0.0; n],
            t1: vec![0.0; n],
            w_ab: vec![0.0; n],
            t2: vec![0.0; n],
            g_plaq: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            force: vec![0.0; 3 * n],
            u1: vec![0.0; n],
            me: vec![0.0; n],
        }
    }
}

/// Operador 1D simétrico K_a = 1 − (1/24) Δ_a = (13/12) I − (1/24)(T_{+a} + T_{-a}) a lo largo del eje `axis`,
/// recorrido por coordenadas `(z, y, x)` con zancadas periódicas sin divisiones enteras.
fn apply_k_1d(bx: &TwdBox, src: &[f64], axis: usize, dst: &mut [f64]) {
    let [lx, ly, lz] = bx.dims;
    let lxy = lx * ly;
    for z in 0..lz {
        let zp = if z + 1 == lz { 0 } else { z + 1 } * lxy;
        let zm = if z == 0 { lz - 1 } else { z - 1 } * lxy;
        let z0 = z * lxy;
        for y in 0..ly {
            let yp = if y + 1 == ly { 0 } else { y + 1 } * lx;
            let ym = if y == 0 { ly - 1 } else { y - 1 } * lx;
            let y0 = y * lx;
            let row = z0 + y0;
            match axis {
                0 => {
                    for x in 0..lx {
                        let xp = if x + 1 == lx { 0 } else { x + 1 };
                        let xm = if x == 0 { lx - 1 } else { x - 1 };
                        let i = row + x;
                        dst[i] = (13.0 / 12.0) * src[i] - (1.0 / 24.0) * (src[row + xp] + src[row + xm]);
                    }
                }
                1 => {
                    let row_p = z0 + yp;
                    let row_m = z0 + ym;
                    for x in 0..lx {
                        let i = row + x;
                        dst[i] = (13.0 / 12.0) * src[i] - (1.0 / 24.0) * (src[row_p + x] + src[row_m + x]);
                    }
                }
                _ => {
                    let row_p = zp + y0;
                    let row_m = zm + y0;
                    for x in 0..lx {
                        let i = row + x;
                        dst[i] = (13.0 / 12.0) * src[i] - (1.0 / 24.0) * (src[row_p + x] + src[row_m + x]);
                    }
                }
            }
        }
    }
}

/// Operador 1D simétrico y estrictamente local M_a = 1 − 2 u_a + 3 u_a² con u_a = −(1/24) Δ_a,
/// recorrido por coordenadas `(z, y, x)` sin divisiones enteras.
fn apply_m_inv2_1d_scratch(bx: &TwdBox, src: &[f64], axis: usize, u1: &mut [f64], dst: &mut [f64]) {
    let [lx, ly, lz] = bx.dims;
    let lxy = lx * ly;
    let diff_pass = |inp: &[f64], out: &mut [f64], is_second: bool, orig: &[f64]| {
        for z in 0..lz {
            let zp = if z + 1 == lz { 0 } else { z + 1 } * lxy;
            let zm = if z == 0 { lz - 1 } else { z - 1 } * lxy;
            let z0 = z * lxy;
            for y in 0..ly {
                let yp = if y + 1 == ly { 0 } else { y + 1 } * lx;
                let ym = if y == 0 { ly - 1 } else { y - 1 } * lx;
                let y0 = y * lx;
                let row = z0 + y0;
                match axis {
                    0 => {
                        for x in 0..lx {
                            let xp = if x + 1 == lx { 0 } else { x + 1 };
                            let xm = if x == 0 { lx - 1 } else { x - 1 };
                            let i = row + x;
                            let u = -(1.0 / 24.0) * (inp[row + xp] - 2.0 * inp[i] + inp[row + xm]);
                            out[i] = if is_second { orig[i] - 2.0 * inp[i] + 3.0 * u } else { u };
                        }
                    }
                    1 => {
                        let row_p = z0 + yp;
                        let row_m = z0 + ym;
                        for x in 0..lx {
                            let i = row + x;
                            let u = -(1.0 / 24.0) * (inp[row_p + x] - 2.0 * inp[i] + inp[row_m + x]);
                            out[i] = if is_second { orig[i] - 2.0 * inp[i] + 3.0 * u } else { u };
                        }
                    }
                    _ => {
                        let row_p = zp + y0;
                        let row_m = zm + y0;
                        for x in 0..lx {
                            let i = row + x;
                            let u = -(1.0 / 24.0) * (inp[row_p + x] - 2.0 * inp[i] + inp[row_m + x]);
                            out[i] = if is_second { orig[i] - 2.0 * inp[i] + 3.0 * u } else { u };
                        }
                    }
                }
            }
        }
    };
    diff_pass(src, u1, false, src);
    diff_pass(u1, dst, true, src);
}

/// Fuerza magnética exacta −∂H_B/∂A_a del hamiltoniano gauge-invariante de 4.º orden `Yee-4`:
///   H_B = ½ Σ_{a<b} ‖K_a K_b F_{ab}‖²  ⇒  G_{ab} = K_a² K_b² F_{ab},  Ė_a = −Σ_{b≠a} D_b† G_{ab}.
fn yee4_magnetic_force_into(bx: &TwdBox, a_links: &[f64], sc: &mut Yee4Scratch) -> f64 {
    let [lx, ly, lz] = bx.dims;
    let lxy = lx * ly;
    let n = lxy * lz;
    let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
    let mut e_mag = 0.0;

    for (pidx, &(a, b)) in pairs.iter().enumerate() {
        let a_off = a * n;
        let b_off = b * n;
        for z in 0..lz {
            let zp = if z + 1 == lz { 0 } else { z + 1 } * lxy;
            let z0 = z * lxy;
            for y in 0..ly {
                let yp = if y + 1 == ly { 0 } else { y + 1 } * lx;
                let y0 = y * lx;
                let row = z0 + y0;
                for x in 0..lx {
                    let i = row + x;
                    let xp = if x + 1 == lx { 0 } else { x + 1 };
                    let ip_a = match a {
                        0 => row + xp,
                        1 => z0 + yp + x,
                        _ => zp + y0 + x,
                    };
                    let ip_b = match b {
                        0 => row + xp,
                        1 => z0 + yp + x,
                        _ => zp + y0 + x,
                    };
                    sc.f_ab[i] = a_links[a_off + i] + a_links[b_off + ip_a] - a_links[a_off + ip_b] - a_links[b_off + i];
                }
            }
        }
        apply_k_1d(bx, &sc.f_ab, b, &mut sc.t1);
        apply_k_1d(bx, &sc.t1, a, &mut sc.w_ab);
        e_mag += 0.5 * sc.w_ab.iter().map(|v| v * v).sum::<f64>();
        apply_k_1d(bx, &sc.w_ab, a, &mut sc.t2);
        apply_k_1d(bx, &sc.t2, b, &mut sc.g_plaq[pidx]);
    }

    sc.force.fill(0.0);
    for (pidx, &(a, b)) in pairs.iter().enumerate() {
        let a_off = a * n;
        let b_off = b * n;
        let gp = &sc.g_plaq[pidx];
        for z in 0..lz {
            let zm = if z == 0 { lz - 1 } else { z - 1 } * lxy;
            let z0 = z * lxy;
            for y in 0..ly {
                let ym = if y == 0 { ly - 1 } else { y - 1 } * lx;
                let y0 = y * lx;
                let row = z0 + y0;
                for x in 0..lx {
                    let i = row + x;
                    let xm = if x == 0 { lx - 1 } else { x - 1 };
                    let im_b = match b {
                        0 => row + xm,
                        1 => z0 + ym + x,
                        _ => zm + y0 + x,
                    };
                    sc.force[a_off + i] -= gp[i] - gp[im_b];
                    let im_a = match a {
                        0 => row + xm,
                        1 => z0 + ym + x,
                        _ => zm + y0 + x,
                    };
                    sc.force[b_off + i] += gp[i] - gp[im_a];
                }
            }
        }
    }
    e_mag
}

/// Energía electromagnética exacta del hamiltoniano `Yee-4`: H = ½ Σ_a ⟨E_a, M_a E_a⟩ + ½ Σ_{a<b} ‖W_{ab}‖²,
/// reutilizando el espacio temporal `sc` sin asignaciones en bucles.
fn yee4_total_energy_scratch(bx: &TwdBox, a_links: &[f64], e_links: &[f64], sc: &mut Yee4Scratch) -> f64 {
    let n = bx.n();
    let e_mag = yee4_magnetic_force_into(bx, a_links, sc);
    let mut e_el = 0.0;
    for a in 0..3 {
        let es = &e_links[(a * n)..((a + 1) * n)];
        apply_m_inv2_1d_scratch(bx, es, a, &mut sc.u1, &mut sc.me);
        e_el += 0.5 * es.iter().zip(&sc.me).map(|(x, y)| x * y).sum::<f64>();
    }
    e_el + e_mag
}

/// Integrador simpléctico de 4.º orden de Yoshida–Suzuki S₄ para el fotón real `Yee-4` en 3D
/// con fusión de medios impulsos consecutivos (FSAL) y búferes `sc` reutilizados (0 asignaciones por paso).
fn yee4_suzuki_s4_substeps_scratch(
    bx: &TwdBox,
    a_links: &mut [f64],
    e_links: &mut [f64],
    dt: f64,
    sub: usize,
    sc: &mut Yee4Scratch,
) {
    if sub == 0 {
        return;
    }
    let n = bx.n();
    let w1 = 1.0 / (2.0 - 2.0f64.cbrt());
    let w0 = 1.0 - 2.0 * w1;
    let h = dt / sub as f64;
    let kick_half = 0.5 * w1 * h;
    let kick_mid = 0.5 * (w1 + w0) * h;
    let kick_join = w1 * h;

    let drift = |a_links: &mut [f64], e_links: &[f64], step: f64, sc: &mut Yee4Scratch| {
        for a in 0..3 {
            let es = &e_links[(a * n)..((a + 1) * n)];
            apply_m_inv2_1d_scratch(bx, es, a, &mut sc.u1, &mut sc.me);
            let a_dst = &mut a_links[(a * n)..((a + 1) * n)];
            for (av, &mv) in a_dst.iter_mut().zip(&sc.me) {
                *av -= step * mv;
            }
        }
    };

    // Primer medio impulso FSAL: E ← E − (w₁ h / 2) F(A)
    let _ = yee4_magnetic_force_into(bx, a_links, sc);
    for (ev, &fv) in e_links.iter_mut().zip(&sc.force) {
        *ev -= kick_half * fv;
    }
    for s in 0..sub {
        drift(a_links, e_links, w1 * h, sc);
        let _ = yee4_magnetic_force_into(bx, a_links, sc);
        for (ev, &fv) in e_links.iter_mut().zip(&sc.force) {
            *ev -= kick_mid * fv;
        }
        drift(a_links, e_links, w0 * h, sc);
        let _ = yee4_magnetic_force_into(bx, a_links, sc);
        for (ev, &fv) in e_links.iter_mut().zip(&sc.force) {
            *ev -= kick_mid * fv;
        }
        drift(a_links, e_links, w1 * h, sc);
        let _ = yee4_magnetic_force_into(bx, a_links, sc);
        let k_end = if s + 1 < sub { kick_join } else { kick_half };
        for (ev, &fv) in e_links.iter_mut().zip(&sc.force) {
            *ev -= k_end * fv;
        }
    }
}

/// Fase 20 (Vía A — Acoplamiento completo 3D en espacio real `Iso-SC+FCC S₄` + `Yee-4 S₄` + propagación
/// de onda polarizada en espacio real):
/// 1. Acopla en la MISMA malla 6³ el fermión local Iso-SC+FCC S₄ con el fotón real Yee-4 S₄:
///    verifica unitariedad (<10⁻¹³), ley de Gauss exacta (<10⁻¹²) e invariancia gauge U(1) local (<10⁻¹²).
/// 2. Propaga en espacio real 3D ondas transversales a **igual módulo |k| = π/8** en dirección axial
///    k_ax = (2π/48)(3, 0, 0) (caja periódica 16³) y oblicua k_dg = (2π/48)(2, 2, 1) (caja periódica
///    equivalente 24×24×48) comparando la anisotropía espacial real |c_dg − c_ax| de Yee-2 (salto de rana
///    simétrico de 2.º orden) frente a Yee-4 S₄ (>40× menor a |k| = π/8, escalando como O(k⁻²))
///    y la conservación simpléctica de energía (<10⁻⁵).
/// 3. Propaga una onda linealmente polarizada a 45° en dirección oblicua k = (2π/16)(2, 1, 1) durante T = 10:
///    en `Yee-4 S₄` la fuga de polarización es O(k⁷) (~3,8×10⁻⁵ rad, >16 000× menor), mientras en
///    Mlodinow–Brun (2025) al mismo k oblicuo rota ~0,637 rad (birrefringencia directa O(k²)).
pub fn run_via_a_coupled_yee4_3d(dt: f64) -> Vec<f64> {
    let dt = clamp_finite(dt, 0.10, 0.30, 0.25);
    let r_opt = 2.0 / 3.0f64.sqrt();
    let specs = build_iso_bonds(r_opt);
    let w1 = 1.0 / (2.0 - 2.0f64.cbrt());
    let w0 = 1.0 - 2.0 * w1;
    let gates_w1: Vec<G8> = specs
        .iter()
        .map(|s| bond_gate_from_m(&s.m_mat, if s.is_fcc { 0.0 } else { r_opt }, 0.5 * w1 * dt))
        .collect();
    let gates_w0: Vec<G8> = specs
        .iter()
        .map(|s| bond_gate_from_m(&s.m_mat, if s.is_fcc { 0.0 } else { r_opt }, 0.5 * w0 * dt))
        .collect();

    // --- Parte 1: Acoplamiento completo 6³ Fermión Iso-SC+FCC S₄ + Fotón Yee-4 S₄ ---
    let circ6 = IsoCircuit { specs: &specs, gates_s2: &[], gates_w1: &gates_w1, gates_w0: &gates_w0 };
    let mut sc6 = Yee4Scratch::new(6 * 6 * 6);
    let [norm_drift, gauss_res, gauge_dens_err, gauge_e_err] =
        run_iso_u1_6cubed_harness(&circ6, dt, 0x20A0_4444, 0.25, |bx, a, e, dt_s| {
            yee4_suzuki_s4_substeps_scratch(bx, a, e, dt_s, 2, &mut sc6);
        });

    // --- Parte 2: Propagación real en 3D (isotropía a igual |k| = π/8 Yee-2 vs Yee-4 S₄ + birrefringencia 45° en 16³) ---
    let dk16 = 2.0 * PI / 16.0;

    let measure_mode_speed = |dims: [usize; 3], m_vec: [isize; 3], use_yee4: bool, mix_45: bool| -> (f64, f64, f64) {
        let bx_m = TwdBox {
            dims,
            twist: [cx(1.0, 0.0); 3],
        };
        let nm = bx_m.n();
        let kv = [
            2.0 * PI * m_vec[0] as f64 / dims[0] as f64,
            2.0 * PI * m_vec[1] as f64 / dims[1] as f64,
            2.0 * PI * m_vec[2] as f64 / dims[2] as f64,
        ];
        let knorm = (kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2]).sqrt();
        // Matriz dinámica exacta 3×3 D_{ab} = α_a α_b (|q|² δ_{ab} − q_a q_b) en la base v_a = M_a^{-1/2} A_a:
        // sus 2 autovectores con ω² > 0 son las dos polarizaciones transversas exactas de la red!
        let mut m_op = [1.0f64; 3];
        let mut alpha = [1.0f64; 3];
        let mut qv = [0.0f64; 3];
        for ax in 0..3 {
            let s = (0.5 * kv[ax]).sin();
            if use_yee4 {
                let u = (1.0 / 6.0) * s * s;
                let kop = 1.0 + u;
                m_op[ax] = 1.0 - 2.0 * u + 3.0 * u * u;
                alpha[ax] = m_op[ax].sqrt() * kop;
                qv[ax] = kop * 2.0 * s;
            } else {
                qv[ax] = 2.0 * s;
            }
        }
        let q2 = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2];
        let mut dmat = [0.0f64; 9];
        for a in 0..3 {
            for b in 0..3 {
                dmat[a * 3 + b] = alpha[a] * alpha[b] * if a == b { q2 - qv[a] * qv[a] } else { -qv[a] * qv[b] };
            }
        }
        // `jacobi_symmetric` devuelve autovalores ascendentes: índices 2 y 1 son los 2 modos transversos (ω² > 0).
        let (_evals, vecs) = crate::linalg::jacobi_symmetric(&dmat, 3);
        let v1 = [vecs[2][0], vecs[2][1], vecs[2][2]];
        let v2 = [vecs[1][0], vecs[1][1], vecs[1][2]];
        let inv_sq2 = std::f64::consts::FRAC_1_SQRT_2;
        let v_init = if mix_45 {
            [
                inv_sq2 * (v1[0] + v2[0]),
                inv_sq2 * (v1[1] + v2[1]),
                inv_sq2 * (v1[2] + v2[2]),
            ]
        } else {
            v1
        };
        let v_orth = if mix_45 {
            [
                inv_sq2 * (v1[0] - v2[0]),
                inv_sq2 * (v1[1] - v2[1]),
                inv_sq2 * (v1[2] - v2[2]),
            ]
        } else {
            v2
        };

        let [nx, ny, nz] = dims;
        // Tablas trigonométricas 1D precalculadas para eliminar millones de `cos()` y divisiones `coords(i)`
        let ex: Vec<(f64, f64)> = (0..nx).map(|x| { let (s, c) = (kv[0] * x as f64).sin_cos(); (c, s) }).collect();
        let ey: Vec<(f64, f64)> = (0..ny).map(|y| { let (s, c) = (kv[1] * y as f64).sin_cos(); (c, s) }).collect();
        let ez: Vec<(f64, f64)> = (0..nz).map(|z| { let (s, c) = (kv[2] * z as f64).sin_cos(); (c, s) }).collect();
        let half_cs: [(f64, f64); 3] = [
            { let (s, c) = (0.5 * kv[0]).sin_cos(); (c, s) },
            { let (s, c) = (0.5 * kv[1]).sin_cos(); (c, s) },
            { let (s, c) = (0.5 * kv[2]).sin_cos(); (c, s) },
        ];
        let amp_init = [
            m_op[0].sqrt() * v_init[0],
            m_op[1].sqrt() * v_init[1],
            m_op[2].sqrt() * v_init[2],
        ];
        let inv_sqrt_m = [
            1.0 / m_op[0].sqrt(),
            1.0 / m_op[1].sqrt(),
            1.0 / m_op[2].sqrt(),
        ];

        let mut a = vec![0.0; 3 * nm];
        let mut e = vec![0.0; 3 * nm];
        for (z, &(cz, sz)) in ez.iter().enumerate() {
            let z_off = z * ny * nx;
            for (y, &(cy, sy)) in ey.iter().enumerate() {
                let cyz = cy * cz - sy * sz;
                let syz = sy * cz + cy * sz;
                let row = z_off + y * nx;
                for (x, &(cx_, sx_)) in ex.iter().enumerate() {
                    let c0 = cx_ * cyz - sx_ * syz;
                    let s0 = sx_ * cyz + cx_ * syz;
                    let i = row + x;
                    for ax in 0..3 {
                        a[ax * nm + i] = amp_init[ax] * (c0 * half_cs[ax].0 - s0 * half_cs[ax].1);
                    }
                }
            }
        }
        let mut sc_m = if use_yee4 { Some(Yee4Scratch::new(nm)) } else { None };
        let mut curl_sc = if use_yee4 { Vec::new() } else { vec![0.0; 3 * nm] };
        let e0 = match sc_m.as_mut() {
            Some(sc) => yee4_total_energy_scratch(&bx_m, &a, &e, sc),
            None => 1.0,
        };
        // Proyección simultánea de las 3 componentes sobre el modo `kv` en una sola pasada sin `cos()`.
        let proj_mode = |a_arr: &[f64]| -> [f64; 3] {
            let mut sum_c = [0.0f64; 3];
            let mut sum_s = [0.0f64; 3];
            let a0 = &a_arr[0..nm];
            let a1 = &a_arr[nm..2 * nm];
            let a2 = &a_arr[2 * nm..3 * nm];
            for (z, &(cz, sz)) in ez.iter().enumerate() {
                let z_off = z * ny * nx;
                for (y, &(cy, sy)) in ey.iter().enumerate() {
                    let cyz = cy * cz - sy * sz;
                    let syz = sy * cz + cy * sz;
                    let row = z_off + y * nx;
                    for (x, &(cx_, sx_)) in ex.iter().enumerate() {
                        let c0 = cx_ * cyz - sx_ * syz;
                        let s0 = sx_ * cyz + cx_ * syz;
                        let i = row + x;
                        let v0 = a0[i];
                        let v1 = a1[i];
                        let v2 = a2[i];
                        sum_c[0] += v0 * c0;
                        sum_s[0] += v0 * s0;
                        sum_c[1] += v1 * c0;
                        sum_s[1] += v1 * s0;
                        sum_c[2] += v2 * c0;
                        sum_s[2] += v2 * s0;
                    }
                }
            }
            let scale = 2.0 / nm as f64;
            [
                scale * inv_sqrt_m[0] * (sum_c[0] * half_cs[0].0 - sum_s[0] * half_cs[0].1),
                scale * inv_sqrt_m[1] * (sum_c[1] * half_cs[1].0 - sum_s[1] * half_cs[1].1),
                scale * inv_sqrt_m[2] * (sum_c[2] * half_cs[2].0 - sum_s[2] * half_cs[2].1),
            ]
        };
        let dot3 = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let c1_0 = dot3(proj_mode(&a), v_init);
        let n_steps = if mix_45 { 40usize } else { 16usize };
        let h_step = if mix_45 { 0.25f64 } else { 0.20f64 }; // T = 10,0 para birrefringencia 45°!
        let mut max_pol_leak = 0.0f64;
        let mut c1_hist = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            if let Some(sc) = sc_m.as_mut() {
                yee4_suzuki_s4_substeps_scratch(&bx_m, &mut a, &mut e, h_step, 2, sc);
            } else {
                maxwell_3d_substeps_scratch(&bx_m, &mut a, &mut e, h_step, 4, &mut curl_sc);
            }
            let pm = proj_mode(&a);
            let c1 = dot3(pm, v_init);
            let c2 = dot3(pm, v_orth);
            c1_hist.push(c1);
            max_pol_leak = crate::util::max_propagating_nan(max_pol_leak, (c2 / c1_0.abs().max(1e-12)).abs());
        }
        let e1 = match sc_m.as_mut() {
            Some(sc) => yee4_total_energy_scratch(&bx_m, &a, &e, sc),
            None => 1.0,
        };
        let e_drift = ((e1 - e0) / e0.max(1e-30)).abs();
        let mut om_sum = 0.0;
        let mut om_cnt = 0usize;
        for (idx, &c1) in c1_hist.iter().enumerate() {
            let t = (idx + 1) as f64 * h_step;
            let r = (c1 / c1_0).clamp(-1.0, 1.0);
            if r.abs() < 0.85 && knorm * t < 2.7 {
                om_sum += r.acos() / t;
                om_cnt += 1;
            }
        }
        let c_meas = (om_sum / om_cnt.max(1) as f64) / knorm;
        (c_meas, max_pol_leak, e_drift)
    };

    // Comparación rigurosa a IGUAL |k| = π/8 (= 3·2π/48) en paralelo con orden LPT (24×24×48 primero):
    // - Dirección axial k_ax = (π/8, 0, 0) en caja periódica 16³ (equivalente a [3,0,0] en 48³);
    // - Dirección oblicua k_dg = (2π/24, 2π/24, 2π/48) en caja periódica 24×24×48 (exactamente igual a [2,2,1] en 48³);
    // - Superposición lineal a 45° en dirección oblicua k = (2π/16)(2,1,1) durante T = 10.
    struct ModeJob {
        slot: usize,
        dims: [usize; 3],
        modes: [isize; 3],
        use_y4: bool,
        mix45: bool,
    }
    let mode_jobs = [
        ModeJob { slot: 3, dims: [24, 24, 48], modes: [1, 1, 1], use_y4: true, mix45: false },  // c_dg_y4 (más pesado: 24×24×48 Yee-4)
        ModeJob { slot: 1, dims: [24, 24, 48], modes: [1, 1, 1], use_y4: false, mix45: false }, // c_dg_y2
        ModeJob { slot: 4, dims: [16, 16, 16], modes: [2, 1, 1], use_y4: true, mix45: true },   // c_obl_y4
        ModeJob { slot: 2, dims: [16, 16, 16], modes: [1, 0, 0], use_y4: true, mix45: false },  // c_ax_y4
        ModeJob { slot: 0, dims: [16, 16, 16], modes: [1, 0, 0], use_y4: false, mix45: false }, // c_ax_y2
    ];
    let mut mode_res: Vec<(usize, (f64, f64, f64))> =
        crate::util::par_map(&mode_jobs, |job| {
            (job.slot, measure_mode_speed(job.dims, job.modes, job.use_y4, job.mix45))
        });
    mode_res.sort_by_key(|(slot, _)| *slot);
    let (c_ax_y2, _, _) = mode_res[0].1;
    let (c_dg_y2, _, _) = mode_res[1].1;
    let (c_ax_y4, _, e_dr_ax) = mode_res[2].1;
    let (c_dg_y4, _, e_dr_dg) = mode_res[3].1;
    let (c_obl_y4, pol_leak_y4, e_dr_obl) = mode_res[4].1;

    // Rotación exacta de polarización en Mlodinow–Brun (2025) al MISMO vector de onda oblicuo k = (2π/16)(2,1,1)
    // tras 16 pasos de paso efectivo 1 (o 40 pasos a dt = 0,25 ⇒ T = 10): Δθ = T · (ω(k) − ω(−k))/2!
    let k_obl = [2.0 * dk16, dk16, dk16];
    let om_mb_p = published_photon_omega(0, k_obl);
    let om_mb_m = published_photon_omega(0, [-k_obl[0], -k_obl[1], -k_obl[2]]);
    let pol_rot_mb = (10.0 * 0.5 * (om_mb_p - om_mb_m)).abs();

    // Salida (13 floats):
    // [0..4]: norm_drift, gauss_res, gauge_dens_err, gauge_e_err (6³ acoplado Iso-SC+FCC S₄ + Yee-4 S₄)
    // [4..8]: c_ax_y2, c_dg_y2, c_ax_y4, c_dg_y4 (velocidades reales a igual |k| = π/8: Yee-2 vs Yee-4 S₄)
    // [8..13]: c_obl_y4, pol_leak_y4, pol_rot_mb, max_e_drift_y4, aniso_ratio_y2_over_y4
    let aniso_y2 = (c_dg_y2 - c_ax_y2).abs();
    let aniso_y4 = (c_dg_y4 - c_ax_y4).abs();
    let aniso_ratio = aniso_y2 / aniso_y4.max(1e-12);
    let max_e_drift = crate::util::max_propagating_nan(
        crate::util::max_propagating_nan(e_dr_ax, e_dr_dg),
        e_dr_obl,
    );
    vec![
        norm_drift,
        gauss_res,
        gauge_dens_err,
        gauge_e_err,
        c_ax_y2,
        c_dg_y2,
        c_ax_y4,
        c_dg_y4,
        c_obl_y4,
        pol_leak_y4,
        pol_rot_mb,
        max_e_drift,
        aniso_ratio,
    ]
}

/// Resultado tipado de la Vía A Fase 20 (acoplamiento 3D Iso-SC+FCC S₄ + Yee-4 S₄ en espacio real).
#[derive(Clone, Debug)]
pub struct CoupledYee4Result {
    pub norm_drift: f64,
    pub gauss_res: f64,
    pub gauge_dens_err: f64,
    pub gauge_e_err: f64,
    pub c_ax_y2: f64,
    pub c_dg_y2: f64,
    pub c_ax_y4: f64,
    pub c_dg_y4: f64,
    pub c_obl_y4: f64,
    pub pol_leak_y4: f64,
    pub pol_rot_mb: f64,
    pub max_e_drift_y4: f64,
    pub aniso_ratio_y2_over_y4: f64,
}

impl CoupledYee4Result {
    /// Serialización plana de 13 floats compatible con la frontera WASM/JS.
    pub fn to_vec(&self) -> Vec<f64> {
        vec![
            self.norm_drift,
            self.gauss_res,
            self.gauge_dens_err,
            self.gauge_e_err,
            self.c_ax_y2,
            self.c_dg_y2,
            self.c_ax_y4,
            self.c_dg_y4,
            self.c_obl_y4,
            self.pol_leak_y4,
            self.pol_rot_mb,
            self.max_e_drift_y4,
            self.aniso_ratio_y2_over_y4,
        ]
    }
}

/// Variante tipada interna de `run_via_a_coupled_yee4_3d` (sin índices mágicos en consumidores Rust).
pub fn run_via_a_coupled_yee4_3d_typed(dt: f64) -> CoupledYee4Result {
    let v = run_via_a_coupled_yee4_3d(dt);
    CoupledYee4Result {
        norm_drift: v[0],
        gauss_res: v[1],
        gauge_dens_err: v[2],
        gauge_e_err: v[3],
        c_ax_y2: v[4],
        c_dg_y2: v[5],
        c_ax_y4: v[6],
        c_dg_y4: v[7],
        c_obl_y4: v[8],
        pol_leak_y4: v[9],
        pol_rot_mb: v[10],
        max_e_drift_y4: v[11],
        aniso_ratio_y2_over_y4: v[12],
    }
}

/// Exportación WASM libre (sin estado) de Vía A Fase 18 (`via_a_realspace_n4_qca`).
#[wasm_bindgen]
pub fn batch_via_a_realspace_n4_qca(dt: f64) -> Vec<f64> {
    run_via_a_realspace_n4_qca(dt)
}

/// Exportación WASM libre (sin estado) de Vía A Fase 19 (`via_a_chiral_kaplan_sen_n4`).
#[wasm_bindgen]
pub fn batch_via_a_chiral_kaplan_sen_n4(l_slab: u32, m_bulk: f64) -> Vec<f64> {
    run_via_a_chiral_kaplan_sen_n4(l_slab as usize, m_bulk)
}

/// Exportación WASM libre (sin estado) de Vía A Fase 20 (`via_a_coupled_yee4_3d`).
#[wasm_bindgen]
pub fn batch_via_a_coupled_yee4_3d(dt: f64) -> Vec<f64> {
    run_via_a_coupled_yee4_3d(dt)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 18 (Vía A): QCA 3+1D isotrópico de orden n = 4 en espacio real con acoplamiento U(1)
    /// dinámico y ley de Gauss exacta, contraste S₂ vs S₄ Yoshida–Suzuki y auditoría de 5 fotones 3+1D
    /// (Mlodinow–Brun 2025, Bisio et al. 2016, Eon et al. 2023 fijo/palindrómico y nuevo Yee-4 S₄).
    pub fn via_a_realspace_n4_qca(&self, dt: f64) -> Vec<f64> {
        batch_via_a_realspace_n4_qca(dt)
    }

    /// Fase 19 (Vía A — extensión quiral 4+1D): frontera quiral de Kaplan–Sen (2024) en losa finita
    /// comparando núcleo cúbico estándar vs Iso-SC+FCC (isotropía direccional exacta) vs Symanzik-4
    /// (cono de Weyl de orden n = 4 exacto sin dobladores, preservando la cancelación de Golterman–Shamir).
    pub fn via_a_chiral_kaplan_sen_n4(&self, l_slab: u32, m_bulk: f64) -> Vec<f64> {
        batch_via_a_chiral_kaplan_sen_n4(l_slab, m_bulk)
    }

    /// Fase 20 (Vía A — acoplamiento 3D completo en espacio real): une el fermión Iso-SC+FCC S₄ con
    /// el fotón real simpléctico `Yee-4 S₄` en la misma malla 6³ (Gauss e invariancia gauge exactas)
    /// y propaga ondas polarizadas en 16³ (isotropía axial vs diagonal y cero rotación de polarización
    /// frente a la birrefringencia directa de Mlodinow–Brun 2025).
    pub fn via_a_coupled_yee4_3d(&self, dt: f64) -> Vec<f64> {
        batch_via_a_coupled_yee4_3d(dt)
    }
}
