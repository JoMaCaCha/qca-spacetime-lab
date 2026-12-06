//! Dos problemas sin malla de la gravedad análoga (§2.28) y de la materia oscura autointeractuante
//! (§2.6):
//! - **Unruh de fermiones con el mar lleno.** El mar de Wilson–Dirac 1D (r = 1, m = 0) de la cadena
//!   infinita, con la matriz de correlación por una integral en k, restringido a ℓ sitios. El generador
//!   de Casini–Huerta de red pesa sitios y enlaces con x(ℓ − x)/ℓ (sitios en x = j + ½ del intervalo
//!   [0, ℓ]); sus modos están ocupados según Fermi–Dirac con T = 1/2π (Bisognano–Wichmann). Con
//!   dt > 0 el mar es el de Floquet del Trotter simétrico de §2.25 (celda de dos sitios).
//! - **Núcleo de Thomas–Fermi.** Lane–Emden con saturación, h″ + 2h′/r = −4πγ·ρ(h) con h = |g|·f(ρ),
//!   frente al estado fundamental de Gross–Pitaevskii–Poisson radial con la misma N (tiempo
//!   imaginario con la cinética implícita), los dos en el espacio infinito y sin restar ⟨ρ⟩.

use crate::linalg::{self, expm_c64, C};
use crate::util::clamp_finite;
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

#[inline]
fn cz() -> C {
    C::new(0.0, 0.0)
}

/// Hopping de Wilson–Dirac c_x†·A·c_{x+1} con A = −(r/2)σ_z − (i/2)σ_x (base de espín (↑, ↓)).
fn hop(r: f64) -> [C; 4] {
    [C::new(-0.5 * r, 0.0), C::new(0.0, -0.5), C::new(0.0, -0.5), C::new(0.5 * r, 0.0)]
}

/// Multiplicación 4×4 en pila (fila mayor) sin asignaciones en el heap.
#[inline]
fn mul4(x: &[C; 16], y: &[C; 16]) -> [C; 16] {
    let mut rr = [cz(); 16];
    for i in 0..4 {
        for k in 0..4 {
            let xik = x[i * 4 + k];
            if xik.re == 0.0 && xik.im == 0.0 {
                continue;
            }
            for j in 0..4 {
                rr[i * 4 + j] += xik * y[k * 4 + j];
            }
        }
    }
    rr
}

/// Proyector del mar en la cadena infinita, P(d) = (1/N_k)·Σ_k e^{ikd}·P₋(k), para |d| < ℓ.
/// dt = 0: P₋ del hamiltoniano H(k) = sen k·σ_x + (m + r(1 − cos k))·σ_z.
/// dt > 0: celda de dos sitios y U(K) = E(dt/2)·O(dt/2)·L(dt)·O(dt/2)·E(dt/2), con las bandas de
/// cuasi-energía negativa llenas (dt ≤ 1,5 < π/2 evita plegado de Floquet).
/// Devuelve la matriz 2ℓ × 2ℓ del intervalo (sitio, espín).
fn sea_correlation(ell: usize, m: f64, r: f64, dt: f64, nk: usize) -> Vec<C> {
    let n2 = 2 * ell;
    let mut cmat = vec![cz(); n2 * n2];
    if ell == 0 || nk == 0 {
        return cmat;
    }
    let dt = clamp_finite(dt, 0.0, 1.5, 0.0);
    let inv_nk = 1.0 / nk as f64;
    if dt <= 0.0 {
        // Por hermiticidad P(−d) = P(d)†: solo acumulamos d ∈ [0, ℓ] con recurrencia de fase.
        let mut p = vec![[cz(); 4]; ell + 1];
        for j in 0..nk {
            let k = 2.0 * PI * (j as f64 + 0.5) / nk as f64;
            let (sk, ck) = k.sin_cos();
            let ek = C::new(ck, sk);
            let (hx, hz) = (sk, m + r * (1.0 - ck));
            let e = hx.hypot(hz).max(1e-300);
            // P₋ = (1 − (hx σx + hz σz)/e)/2
            let pk = [
                C::new(0.5 * (1.0 - hz / e), 0.0),
                C::new(-0.5 * hx / e, 0.0),
                C::new(-0.5 * hx / e, 0.0),
                C::new(0.5 * (1.0 + hz / e), 0.0),
            ];
            let mut ph = C::new(inv_nk, 0.0);
            for (d, slot) in p.iter_mut().enumerate() {
                if d > 0 && d.is_multiple_of(64) {
                    let (sn, cs) = (k * d as f64).sin_cos();
                    ph = C::new(cs * inv_nk, sn * inv_nk);
                }
                for (dst, &src) in slot.iter_mut().zip(&pk) {
                    *dst += src * ph;
                }
                ph *= ek;
            }
        }
        for x in 0..ell {
            for y in 0..ell {
                if x >= y {
                    let pd = p[x - y];
                    for a in 0..2 {
                        for b in 0..2 {
                            cmat[(2 * x + a) * n2 + 2 * y + b] = pd[2 * a + b];
                        }
                    }
                } else {
                    let pd = p[y - x];
                    for a in 0..2 {
                        for b in 0..2 {
                            cmat[(2 * x + a) * n2 + 2 * y + b] = pd[2 * b + a].conj();
                        }
                    }
                }
            }
        }
        return cmat;
    }
    // Floquet: celda (a, b) = sitios (2j, 2j + 1); índices 0..4 = (a↑, a↓, b↑, b↓)
    let a = hop(r);
    let ad = [a[0].conj(), a[2].conj(), a[1].conj(), a[3].conj()];
    let ncell = ell / 2 + 2;
    let mut p = vec![[cz(); 16]; ncell + 1];
    let mi = C::new(0.0, -1.0);
    // E: enlace dentro de la celda (b ← a por A†, a ← b por A), escalado por −i·dt/2
    let mut he = [cz(); 16];
    let scale = mi * (0.5 * dt);
    for s in 0..2 {
        for t in 0..2 {
            he[s * 4 + 2 + t] = a[s * 2 + t] * scale;
            he[(2 + s) * 4 + t] = ad[s * 2 + t] * scale;
        }
    }
    let ue_vec = expm_c64(&he, 4);
    let mut ue = [cz(); 16];
    if ue_vec.len() == 16 {
        ue.copy_from_slice(&ue_vec);
    }
    let mut ul = [cz(); 16];
    let w = dt * (m + r);
    let (sw, cw) = w.sin_cos();
    for (i, sgn) in [1.0, -1.0, 1.0, -1.0].iter().enumerate() {
        ul[i * 4 + i] = C::new(cw, -sgn * sw);
    }
    for j in 0..nk {
        let kk = 2.0 * PI * (j as f64 + 0.5) / nk as f64;
        let (sk, ck) = kk.sin_cos();
        let (ep, em) = (C::new(ck, sk), C::new(ck, -sk));
        // O = (D(K)·P)·E·(D(K)·P)† es unitariamente semejante a E ⇒ U_O = (D(K)·P)·U_E·(D(K)·P)†
        // (evita N_k llamadas a expm_c64 sin ninguna aproximación).
        let mut uo = [cz(); 16];
        for s in 0..2 {
            for t in 0..2 {
                uo[s * 4 + t] = ue[(2 + s) * 4 + 2 + t];
                uo[s * 4 + 2 + t] = ue[(2 + s) * 4 + t] * em;
                uo[(2 + s) * 4 + t] = ue[s * 4 + 2 + t] * ep;
                uo[(2 + s) * 4 + 2 + t] = ue[s * 4 + t];
            }
        }
        let u1 = mul4(&ue, &uo);
        let u2 = mul4(&u1, &ul);
        let u3 = mul4(&u2, &uo);
        let u = mul4(&u3, &ue);
        let e = linalg::eig(u.to_vec(), 4);
        // las dos bandas de cuasi-energía negativa (λ = e^{−iε·dt}, ε < 0 ⇔ arg λ > 0)
        let mut sel = [[cz(); 4]; 4];
        let mut sel_len = 0usize;
        for (l, v) in e.values.iter().zip(e.vectors.iter()) {
            if l.arg() > 0.0 && v.len() == 4 && sel_len < 4 {
                sel[sel_len].copy_from_slice(v);
                sel_len += 1;
            }
        }
        // ortonormaliza (Gram–Schmidt) por si hay casi degeneración
        for i in 0..sel_len {
            for jj in 0..i {
                let pr: C = sel[jj].iter().zip(&sel[i]).map(|(x, y)| x.conj() * y).sum();
                let (h, t) = sel.split_at_mut(i);
                for (dst, &src) in t[0].iter_mut().zip(&h[jj]) {
                    *dst -= src * pr;
                }
            }
            let nn: f64 = sel[i].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            if nn > 1e-300 {
                for z in sel[i].iter_mut() {
                    *z /= nn;
                }
            }
        }
        let mut pk = [cz(); 16];
        for v in &sel[..sel_len] {
            for x in 0..4 {
                for y in 0..4 {
                    pk[x * 4 + y] += v[x] * v[y].conj();
                }
            }
        }
        let mut ph = C::new(inv_nk, 0.0);
        for (d, slot) in p.iter_mut().enumerate() {
            if d > 0 && d.is_multiple_of(64) {
                let (sn, cs) = (kk * d as f64).sin_cos();
                ph = C::new(cs * inv_nk, sn * inv_nk);
            }
            for (dst, &src) in slot.iter_mut().zip(&pk) {
                *dst += src * ph;
            }
            ph *= ep;
        }
    }
    for x in 0..ell {
        for y in 0..ell {
            let (cx, sx) = (x / 2, x % 2);
            let (cy, sy) = (y / 2, y % 2);
            if cx >= cy {
                let pd = &p[cx - cy];
                for a2 in 0..2 {
                    for b2 in 0..2 {
                        cmat[(2 * x + a2) * n2 + 2 * y + b2] = pd[(2 * sx + a2) * 4 + 2 * sy + b2];
                    }
                }
            } else {
                let pd = &p[cy - cx];
                for a2 in 0..2 {
                    for b2 in 0..2 {
                        cmat[(2 * x + a2) * n2 + 2 * y + b2] = pd[(2 * sy + b2) * 4 + 2 * sx + a2].conj();
                    }
                }
            }
        }
    }
    cmat
}

/// Diagonalización implícita QL de una matriz real simétrica tridiagonal (diagonal `d`, subdiagonal
/// `e` con `e[n-1] = 0`). Devuelve `(autovalores, Z)` con los autovectores en columnas de `Z`
/// (almacenamiento por columnas, O(n²) en total).
fn sym_tridiag_eig(mut d: Vec<f64>, mut e: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    let n = d.len();
    if n == 0 || e.len() < n {
        return (Vec::new(), Vec::new());
    }
    if !d.iter().all(|v| v.is_finite()) || !e[..n].iter().all(|v| v.is_finite()) {
        return (vec![f64::NAN; n], vec![0.0; n * n]);
    }
    let mut z = vec![0.0f64; n * n];
    for i in 0..n {
        z[i * n + i] = 1.0;
    }
    let scale = d
        .iter()
        .chain(&e)
        .fold(0.0f64, |acc, &x| acc.max(x.abs()))
        .max(1e-300);
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if !dd.is_finite() || e[m].abs() <= 1e-15 * dd || e[m].abs() <= 1e-30 * scale {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 100 || e[l].abs() < 1e-300 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r.abs() } else { -r.abs() });
            let (mut s, mut c, mut pv) = (1.0, 1.0, 0.0);
            let mut i = m;
            let mut early = false;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= pv;
                    e[m] = 0.0;
                    early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - pv;
                r = (d[i] - g) * s + 2.0 * c * b;
                pv = s * r;
                d[i + 1] = g + pv;
                g = c * r - b;
                let col_i = i * n;
                let col_ip1 = (i + 1) * n;
                let (left, right) = z.split_at_mut(col_ip1);
                let ci = &mut left[col_i..col_i + n];
                let cip1 = &mut right[..n];
                for (a, b) in ci.iter_mut().zip(cip1.iter_mut()) {
                    let (zi, zip1) = (*a, *b);
                    *a = c * zi - s * zip1;
                    *b = s * zi + c * zip1;
                }
            }
            if early {
                continue;
            }
            d[l] -= pv;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    (d, z)
}

/// Generador de Casini–Huerta de red para Wilson–Dirac con `r = 1`: bajo la transformación unitaria
/// local `W = (1/√2)·[[1, 1], [−i, i]]` en cada sitio, el generador hermítico de 2ℓ×2ℓ se reduce
/// exactamente a una matriz real simétrica tridiagonal de diagonal nula, diagonalizable en O(ℓ²).
fn ch_generator_tridiag_eig_r1(ell: usize, m: f64) -> (Vec<f64>, Vec<f64>) {
    let n2 = 2 * ell;
    let d = vec![0.0f64; n2];
    let mut e = vec![0.0f64; n2];
    let l = ell as f64;
    let beta = |x: f64| x * (l - x) / l;
    for j in 0..ell {
        let xs = j as f64 + 0.5;
        e[2 * j] = beta(xs) * (m + 1.0);
        if j + 1 < ell {
            e[2 * j + 1] = -beta(xs + 0.5);
        }
    }
    sym_tridiag_eig(d, e)
}

/// Los `count` niveles de menor |ω| del generador: [ω/T, n] con T = 1/2π.
pub(crate) fn unruh_levels(ell: usize, dt: f64, count: usize) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let max_ell = 150usize;
    #[cfg(not(target_arch = "wasm32"))]
    let max_ell = 300usize;
    let ell = ell.clamp(4, max_ell);
    let dt = clamp_finite(dt, 0.0, 1.5, 0.0);
    let (m, r) = (0.0, 1.0);
    let cmat = sea_correlation(ell, m, r, dt, 8192);
    let n2 = 2 * ell;
    let count = count.min(n2);
    let (evals, z_cols) = ch_generator_tridiag_eig_r1(ell, m);
    if evals.len() != n2 || z_cols.len() != n2 * n2 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..n2).collect();
    idx.sort_by(|&a, &b| evals[a].abs().total_cmp(&evals[b].abs()));
    let mut out = Vec::with_capacity(2 * count);
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut v = vec![cz(); n2];
    for &j in idx.iter().take(count) {
        let col = &z_cols[j * n2..(j + 1) * n2];
        for site in 0..ell {
            let zm = col[2 * site];
            let zp = col[2 * site + 1];
            v[2 * site] = C::new((zm + zp) * inv_s2, 0.0);
            v[2 * site + 1] = C::new(0.0, (zp - zm) * inv_s2);
        }
        let mut occ = cz();
        for (row, &vx) in cmat.chunks_exact(n2).zip(&v) {
            let mut s = cz();
            for (&cxy, &vy) in row.iter().zip(&v) {
                s += cxy * vy;
            }
            occ += vx.conj() * s;
        }
        out.push(2.0 * PI * evals[j]);
        out.push(occ.re);
    }
    out
}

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
    let mut iters = 0usize;
    while r < 1e4 && iters < 200_000 {
        iters += 1;
        let k1 = rhs(r, y);
        let k2 = rhs(r + 0.5 * dr, [y[0] + 0.5 * dr * k1[0], y[1] + 0.5 * dr * k1[1]]);
        let k3 = rhs(r + 0.5 * dr, [y[0] + 0.5 * dr * k2[0], y[1] + 0.5 * dr * k2[1]]);
        let k4 = rhs(r + dr, [y[0] + dr * k3[0], y[1] + dr * k3[1]]);
        let yn = [y[0] + dr / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]), y[1] + dr / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])];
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
    let ga = g.abs().max(1e-12);
    let f = |rho: f64| rho / (1.0 + rho / emax);
    let (tf_r, tf_rho, edge) = lane_emden(ga, gamma, rho0, emax, 0.0);
    let n_tf = shell_mass(&tf_r, &tf_rho);
    let half_radius = |rs: &[f64], rho: &[f64]| -> f64 {
        if rho.is_empty() {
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
    let mut cp = vec![0.0; n];
    #[cfg(target_arch = "wasm32")]
    let max_gp_iters = 40_000usize;
    #[cfg(not(target_arch = "wasm32"))]
    let max_gp_iters = 80_000usize;
    let mut prev_diff = f64::INFINITY;
    let mut relax = 1.0f64;
    for it in 0..max_gp_iters {
        // Φ(r) = M(<r)/r + ∫_r^∞ 4πρr′dr′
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
        // Desplazar el potencial por su mínimo impide overflow en exp(−dt·V) sin alterar la normalización L².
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
        // Thomas (tridiagonal) con comprobación estricta antes de la sustitución hacia atrás
        let mut sweep_ok = di[0].abs() > 1e-30 && di[0].is_finite();
        if sweep_ok {
            cp[0] = up[0] / di[0];
            rhs_v[0] /= di[0];
            for i in 1..n {
                let den = di[i] - lo[i] * cp[i - 1];
                if !(den.abs() > 1e-30 && den.is_finite()) {
                    sweep_ok = false;
                    break;
                }
                cp[i] = up[i] / den;
                rhs_v[i] = (rhs_v[i] - lo[i] * rhs_v[i - 1]) / den;
            }
        }
        if !sweep_ok {
            break;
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
    let gp_rho: Vec<f64> = u.iter().map(|v| v * v).collect();
    let rh_gp = half_radius(&rg, &gp_rho);
    (vec![n_tf, edge, rh_tf, rh_gp, gp_rho[0]], tf_r, tf_rho, rg, gp_rho)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.28: los 10 niveles más bajos [ω/T, n] del generador de Casini–Huerta (T = 1/2π); dt = 0:
    /// mar del hamiltoniano, dt > 0: mar de Floquet del Trotter simétrico (celda de dos sitios,
    /// dt ≤ 1,5 < π/2 para evitar plegado de zona de Brillouin de Floquet).
    pub fn unruh_occupations(&mut self, ell: u32, dt: f32) -> *const f64 {
        let dt = clamp_finite(dt as f64, 0.0, 1.5, 0.0);
        self.an.out = unruh_levels(ell as usize, dt, 10);
        self.an.out.as_ptr()
    }

    /// Espectro de entrelazamiento ε = ln((1 − ν)/ν) de la correlación del intervalo (los `count`
    /// de menor |ε|), para compararlo con 2π·ω del generador.
    pub fn unruh_entanglement_spectrum(&self, ell: u32, count: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let max_ell = 128usize;
        #[cfg(not(target_arch = "wasm32"))]
        let max_ell = 300usize;
        let ell = (ell as usize).clamp(4, max_ell);
        let c = sea_correlation(ell, 0.0, 1.0, 0.0, 8192);
        let nu = linalg::hermitian_eigvals(c, 2 * ell);
        let mut eps: Vec<f64> = nu
            .into_iter()
            .map(|v| {
                let v = v.clamp(1e-15, 1.0 - 1e-15);
                ((1.0 - v) / v).ln()
            })
            .collect();
        eps.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        eps.truncate((count as usize).min(2 * ell));
        eps
    }

    /// §2.6: problema radial en el espacio infinito: [N, borde TF, R½ TF, R½ GP, ρ₀ GP].
    pub fn thomas_fermi_radial(&mut self, g: f32, gamma: f32, mass_eff: f32, rho0: f32) -> *const f64 {
        let (res, ..) = thomas_fermi_profiles(g as f64, gamma as f64, mass_eff as f64, rho0 as f64, self.e_max as f64);
        self.an.out = res;
        self.an.out.as_ptr()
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

    /// Carga el perfil de Thomas–Fermi con saturación de ρ₀ (espinor simétrico) centrado en la malla:
    /// el de la caja periódica, con ⟨ρ⟩ = N/V restada en la fuente (autoconsistente), como el Poisson
    /// de red. Devuelve [N, borde, R½].
    pub fn seed_thomas_fermi(&mut self, rho0: f32) -> Vec<f64> {
        let gamma = self.grav.gamma_eff() as f64;
        if !rho0.is_finite()
            || rho0 <= 0.0
            || !gamma.is_finite()
            || gamma <= 0.0
            || !self.g.is_finite()
            || !(self.e_max > 0.0 && self.e_max.is_finite())
        {
            return vec![f64::NAN; 3];
        }
        let ga = (self.g as f64).abs().max(1e-12);
        let vol = self.n as f64;
        let mut mean = 0.0;
        let (mut tr, mut trho, mut edge) = lane_emden(ga, gamma, rho0 as f64, self.e_max as f64, mean);
        for _ in 0..6 {
            mean = shell_mass(&tr, &trho) / vol;
            if !mean.is_finite() || mean >= rho0 as f64 {
                return vec![f64::NAN; 3];
            }
            (tr, trho, edge) = lane_emden(ga, gamma, rho0 as f64, self.e_max as f64, mean);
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
            if self.has_walls && self.wall[i] != 0 {
                continue;
            }
            let a = (rho / nc as f64).sqrt() as f32;
            for k in 0..nc {
                self.buffer_read[i * stride + 2 * (k * ncol)] = a;
            }
        }
        self.t = 0;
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
        let prof: Vec<f64> = sum.iter().zip(&cnt).map(|(s, c)| if *c > 0.0 { s / c } else { 0.0 }).collect();
        let rho0 = prof.first().copied().unwrap_or(0.0);
        let mut rh = f64::NAN;
        for b in 1..nb {
            if prof[b] <= 0.5 * rho0 {
                let (r0, r1) = (b as f64 - 0.5, b as f64 + 0.5);
                let d = prof[b - 1] - prof[b];
                let t = if d.abs() > 1e-30 { (prof[b - 1] - 0.5 * rho0) / d } else { 0.0 };
                rh = r0 + t * (r1 - r0);
                break;
            }
        }
        vec![rh, rho0]
    }
}
