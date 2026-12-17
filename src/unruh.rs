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

use crate::fftn::{fft_1d_with_scratch, try_plan_fft_inverse_f64};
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
        // Por hermiticidad P(−d) = P(d)†: solo acumulamos d ∈ [0, ℓ].
        // Con k_j = 2π(j + ½)/N_k, P(d) = (e^{iπd/N_k}/N_k)·IFFT[P_-(k)](d); además pk0 y pk1 son reales
        // y pk3 = 1 − pk0, así que una única IFFT 1D compleja O(N_k log N_k) calcula todo el correlador (P2-10).
        let mut p = vec![[cz(); 4]; ell + 1];
        let mut used_fft = false;
        if ell < nk {
            if let (Some(inv), Some(mut buf)) = (try_plan_fft_inverse_f64(nk), crate::util::try_alloc_vec(nk, cz())) {
                for (j, slot) in buf.iter_mut().enumerate() {
                    let k = 2.0 * PI * (j as f64 + 0.5) / nk as f64;
                    let (sk, ck) = k.sin_cos();
                    let (hx, hz) = (sk, m + r * (1.0 - ck));
                    let e = hx.hypot(hz).max(1e-300);
                    *slot = C::new(0.5 * (1.0 - hz / e), -0.5 * hx / e);
                }
                let mut scratch = Vec::new();
                if fft_1d_with_scratch(&inv, &mut buf, &mut scratch) {
                    let half_step = PI / nk as f64;
                    for (d, slot) in p.iter_mut().enumerate() {
                        let zd = buf[d];
                        let zn = buf[(nk - d) % nk].conj();
                        // a_d = ½(Z_d + Z_{N-d}*), b_d = (−i/2)(Z_d − Z_{N-d}*)
                        let a_d = (zd + zn) * 0.5;
                        let b_d = C::new(0.0, -0.5) * (zd - zn);
                        let (sn, cs) = (half_step * d as f64).sin_cos();
                        let shift = C::new(cs * inv_nk, sn * inv_nk);
                        let p0 = a_d * shift;
                        let p1 = b_d * shift;
                        let p3 = if d == 0 { C::new(1.0, 0.0) - p0 } else { -p0 };
                        *slot = [p0, p1, p1, p3];
                    }
                    used_fft = true;
                }
            }
        }
        if !used_fft {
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
    // Para `ncell < nk` y `nk` planificable, empaquetamos las 4 diagonales reales (2 FFTs) y las 6 entradas
    // triangulares superiores (6 FFTs) en 8 canales de longitud `nk`, reservando el `scratch` por adelantado
    // para garantizar un respaldo directo limpio si fallara cualquier asignación (P2-10).
    let mut fft_pack = if ncell < nk {
        try_plan_fft_inverse_f64(nk).and_then(|inv| {
            let need = 8usize.checked_mul(nk)?;
            let buf = crate::util::try_alloc_vec(need, cz())?;
            let scratch = crate::util::try_alloc_vec(inv.get_inplace_scratch_len(), cz())?;
            Some((inv, buf, scratch))
        })
    } else {
        None
    };
    const UPPER_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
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
        // `u` es unitaria 4×4: su parte antihermítica H_sin = (u − u†)/(2i) es hermítica con los mismos
        // autovectores y autovalores reales Im(λ) = −sin(ε·dt) > 0 ⇔ arg(λ) > 0. Jacobi 4×4 en pila evita
        // ~80 000 reservas de heap de `linalg::eig` (cayendo al solver general solo si |Im(λ)| ≤ 1e-11).
        let mut h_sin = [cz(); 16];
        let neg_half_i = C::new(0.0, -0.5);
        for r in 0..4 {
            for c in 0..4 {
                h_sin[r * 4 + c] = (u[r * 4 + c] - u[c * 4 + r].conj()) * neg_half_i;
            }
        }
        let mut v_jac = [[cz(); 4]; 4];
        for (idx, col) in v_jac.iter_mut().enumerate() {
            col[idx] = C::new(1.0, 0.0);
        }
        let mut converged = false;
        for _ in 0..16 {
            let mut max_off = 0.0f64;
            for p in 0..4 {
                for q in (p + 1)..4 {
                    let apq = h_sin[p * 4 + q];
                    let r = apq.norm();
                    if r > max_off {
                        max_off = r;
                    }
                    let diag_scale = (h_sin[p * 4 + p].re.abs() + h_sin[q * 4 + q].re.abs()).max(1e-300);
                    if r <= 1e-15 * diag_scale {
                        continue;
                    }
                    let u_ph = apq / r;
                    let u_ph_c = u_ph.conj();
                    let app = h_sin[p * 4 + p].re;
                    let aqq = h_sin[q * 4 + q].re;
                    let tau = (aqq - app) / (2.0 * r);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c_rot = 1.0 / (1.0 + t * t).sqrt();
                    let s_rot = t * c_rot;
                    h_sin[p * 4 + p] = C::new(app - t * r, 0.0);
                    h_sin[q * 4 + q] = C::new(aqq + t * r, 0.0);
                    h_sin[p * 4 + q] = cz();
                    h_sin[q * 4 + p] = cz();
                    for k in 0..4 {
                        if k == p || k == q {
                            continue;
                        }
                        let akp = h_sin[k * 4 + p];
                        let akq = h_sin[k * 4 + q];
                        let nkp = akp * c_rot - akq * (u_ph_c * s_rot);
                        let nkq = akp * (u_ph * s_rot) + akq * c_rot;
                        h_sin[k * 4 + p] = nkp;
                        h_sin[p * 4 + k] = nkp.conj();
                        h_sin[k * 4 + q] = nkq;
                        h_sin[q * 4 + k] = nkq.conj();
                    }
                    let (vp_slice, vq_slice) = v_jac.split_at_mut(q);
                    for (vp_k, vq_k) in vp_slice[p].iter_mut().zip(vq_slice[0].iter_mut()) {
                        let vpk = *vp_k;
                        let vqk = *vq_k;
                        *vp_k = vpk * c_rot - vqk * (u_ph_c * s_rot);
                        *vq_k = vpk * (u_ph * s_rot) + vqk * c_rot;
                    }
                }
            }
            if max_off <= 1e-14 {
                converged = true;
                break;
            }
        }
        let mut pk = [cz(); 16];
        let clear_gap = converged && (0..4).all(|i| h_sin[i * 4 + i].re.is_finite() && h_sin[i * 4 + i].re.abs() > 1e-11);
        if clear_gap {
            for (col, vec_col) in v_jac.iter().enumerate() {
                if h_sin[col * 4 + col].re > 0.0 {
                    for x in 0..4 {
                        for y in 0..4 {
                            pk[x * 4 + y] += vec_col[x] * vec_col[y].conj();
                        }
                    }
                }
            }
        } else {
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
            for v in &sel[..sel_len] {
                for x in 0..4 {
                    for y in 0..4 {
                        pk[x * 4 + y] += v[x] * v[y].conj();
                    }
                }
            }
        }
        if let Some((_, ref mut fbuf, _)) = fft_pack {
            fbuf[j] = C::new(pk[0].re, pk[5].re);
            fbuf[nk + j] = C::new(pk[10].re, pk[15].re);
            for (idx, &(rr, cc)) in UPPER_PAIRS.iter().enumerate() {
                fbuf[(2 + idx) * nk + j] = pk[rr * 4 + cc];
            }
        } else {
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
    }
    if let Some((inv, mut fbuf, mut scratch)) = fft_pack {
        for ch in 0..8 {
            inv.process_with_scratch(&mut fbuf[ch * nk..(ch + 1) * nk], &mut scratch);
        }
        let half_step = PI / nk as f64;
        for (d, slot) in p.iter_mut().enumerate() {
            let dn = (nk - d) % nk;
            let (sn, cs) = (half_step * d as f64).sin_cos();
            let shift = C::new(cs * inv_nk, sn * inv_nk);
            let z0 = fbuf[d];
            let z0n = fbuf[dn].conj();
            slot[0] = (z0 + z0n) * (0.5 * shift);
            slot[5] = C::new(0.0, -0.5) * (z0 - z0n) * shift;
            let z1 = fbuf[nk + d];
            let z1n = fbuf[nk + dn].conj();
            slot[10] = (z1 + z1n) * (0.5 * shift);
            slot[15] = C::new(0.0, -0.5) * (z1 - z1n) * shift;
            for (idx, &(rr, cc)) in UPPER_PAIRS.iter().enumerate() {
                let base = (2 + idx) * nk;
                slot[rr * 4 + cc] = fbuf[base + d] * shift;
                // pk[cc, rr](k) = pk[rr, cc](k)* ⇒ IFFT[pk[cc, rr]](d) = IFFT[pk[rr, cc]]((nk − d) % nk)*
                slot[cc * 4 + rr] = fbuf[base + dn].conj() * shift;
            }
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

/// Diagonalización implícita QL de una matriz real simétrica tridiagonal (delega en `linalg::sym_tridiag_ql`).
fn sym_tridiag_eig(d: Vec<f64>, e: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    crate::linalg::sym_tridiag_ql(d, e)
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

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.28: los 10 niveles más bajos [ω/T, n] del generador de Casini–Huerta (T = 1/2π); dt = 0:
    /// mar del hamiltoniano, dt > 0: mar de Floquet del Trotter simétrico (celda de dos sitios,
    /// dt ≤ 1,5 < π/2 para evitar plegado de zona de Brillouin de Floquet).
    pub fn unruh_occupations(&mut self, ell: u32, dt: f32) -> *const f64 {
        let dt = clamp_finite(dt as f64, 0.0, 1.5, 0.0);
        self.batch.unruh_occ = unruh_levels(ell as usize, dt, 10);
        crate::util::slice_ptr_or_null(&self.batch.unruh_occ)
    }

    /// Longitud en `f64` del resultado de `unruh_occupations`.
    pub fn unruh_occupations_len(&self) -> u32 {
        self.batch.unruh_occ.len() as u32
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
}
