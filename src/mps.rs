//! Fase 15 — Teoría cuántica de campos de muchos cuerpos en 1+1D mediante Matrix Product States
//! (MPS + TEBD + MPO de flujo eléctrico exacto):
//!
//! 1. **Modelo de Schwinger cuántico (QED 1+1D con fermiones interactuantes y campo eléctrico
//!    cuantizado):** red escalonada de Kogut–Susskind transformada por Jordan–Wigner,
//!    H = w Σ (σ⁺_n σ⁻_{n+1} + h.c.) + (m/2) Σ (−1)^n σ^z_n + J Σ E_n²,
//!    con ley de Gauss exacta E_n = Σ_{j≤n} [½(σ^z_j + (−1)^j) + q_ext,j].
//!    La evolución de exp(−i dt J Σ E_n²) y exp(−dτ J Σ E_n²) se aplica mediante un MPO exacto
//!    de dimensión de enlace configurable (por defecto E ∈ {−4, …, +4}, D = 9) con compresión *zip-up*
//!    por SVD de Jacobi complejo (precisión ~10⁻¹⁵ sin dependencias externas).
//!    Reproduce:
//!      - **Confinamiento cuántico real:** potencial lineal V(d) = E₀(d) − E₀(0) con tensión de cuerda.
//!      - **Rotura cuántica de la cuerda en tiempo real** con crecimiento de la entropía de
//!        entrelazamiento de von Neumann S_vN(t) a través del corte central.
//! 2. **Renormalización de la velocidad del cono de luz por interacciones en 1+1D (MPS):**
//!    cadena cuántica interactuante (fermiones sin espín / modelo XXZ-Thirring) donde el acoplamiento
//!    Δ modifica la velocidad efectiva del frente de correlación respecto al límite libre Δ = 0.

use crate::linalg::{lq_complex_thin, qr_complex_thin, svd_complex_tall};
use crate::util::{clamp_finite, cx, scaled_norm_c64 as vec_complex_norm, scaled_norm_f64 as slice_real_norm};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use wasm_bindgen::prelude::*;

type C = Complex<f64>;

/// SVD complejo exacto de una matriz A de m × n (fila mayor): A = U · diag(s) · V†,
/// con k = min(m, n), U (m × k), s (k, ordenados decrecientemente), V† (k × n).
/// Delega al solucionador unificado de Jacobi en búferes planos (`crate::linalg::svd_complex_tall`).
pub(crate) fn complex_svd(a: &[C], m: usize, n: usize) -> (Vec<C>, Vec<f64>, Vec<C>) {
    svd_complex_tall(a, m, n)
}

/// Búferes temporales reutilizables del motor MPS para evitar asignaciones de heap por enlace/paso.
#[derive(Default)]
pub(crate) struct MpsScratch {
    th: Vec<C>,
    mat: Vec<C>,
    tmat: Vec<C>,
    tmp: Vec<C>,
    c_rem: Vec<C>,
    next_rem: Vec<C>,
    flux_buf: Vec<i32>,
}

/// Estado Producto de Matrices (MPS) de L sitios con dimensión física d = 2.
/// Cada tensor `a[i]` tiene forma `(dl, 2, dr)` almacenado en orden `(l * 2 + s) * dr + r`.
pub struct Mps {
    pub l: usize,
    pub a: Vec<Vec<C>>,
    pub dl: Vec<usize>,
    pub dr: Vec<usize>,
    /// Valores singulares en el último barrido por cada enlace `0..L-1`.
    pub bond_s: Vec<Vec<f64>>,
    /// Indica si los tensores `1..L` están en forma canónica derecha exacta (`R[i] = I` para `i >= 1`).
    pub(crate) right_canonical: bool,
    pub(crate) scratch: MpsScratch,
}

impl Mps {
    /// Estado producto computacional `bits[i] ∈ {0, 1}` (0 = |↑⟩ con σ^z = +1, 1 = |↓⟩ con σ^z = −1).
    pub fn from_product(bits: &[usize]) -> Self {
        let l = bits.len();
        let mut a = Vec::with_capacity(l);
        for &b in bits {
            let mut t = vec![cx(0.0, 0.0); 2];
            t[b.min(1)] = cx(1.0, 0.0);
            a.push(t);
        }
        Mps {
            l,
            a,
            dl: vec![1; l],
            dr: vec![1; l],
            bond_s: vec![vec![1.0]; l.saturating_sub(1)],
            right_canonical: true,
            scratch: MpsScratch::default(),
        }
    }

    /// Vacío de Néel de la red escalonada de Kogut–Susskind:
    /// par (n = 0, 2, …): |↓⟩ (σ^z = −1, Q = 0); impar (n = 1, 3, …): |↑⟩ (σ^z = +1, Q = 0).
    pub fn neel_vacuum(l: usize) -> Self {
        let bits: Vec<usize> = (0..l).map(|i| usize::from(i.is_multiple_of(2))).collect();
        Self::from_product(&bits)
    }

    /// Puerta de un sitio `u` (2 × 2, fila mayor) en el sitio `i` (in-place sin asignación).
    pub fn apply_one_site(&mut self, i: usize, u: &[C; 4]) {
        if i >= self.l {
            return;
        }
        let dl = self.dl[i];
        let dr = self.dr[i];
        let buf = &mut self.a[i];
        for l in 0..dl {
            let off0 = (l * 2) * dr;
            let off1 = off0 + dr;
            for r in 0..dr {
                let x0 = buf[off0 + r];
                let x1 = buf[off1 + r];
                buf[off0 + r] = u[0] * x0 + u[1] * x1;
                buf[off1 + r] = u[2] * x0 + u[3] * x1;
            }
        }
        self.right_canonical = false;
    }

    /// Desplaza el centro de ortogonalidad un sitio hacia la derecha (`i → i + 1`) mediante QR de Householder.
    fn move_center_right(&mut self, i: usize) {
        if i + 1 >= self.l {
            return;
        }
        let rows = self.dl[i] * 2;
        let cols = self.dr[i];
        let k = rows.min(cols);
        if k == 0 {
            return;
        }
        let (q_mat, r_mat) = qr_complex_thin(&self.a[i], rows, cols);
        if q_mat.len() != rows * k || r_mat.len() != k * cols {
            return;
        }
        // Absorber R (trapezoidal superior) en a[i + 1] reutilizando `scratch.tmp`
        let dr_next = self.dr[i + 1];
        let nb_len = k * 2 * dr_next;
        self.scratch.tmp.clear();
        if !crate::util::try_resize_vec(&mut self.scratch.tmp, nb_len, cx(0.0, 0.0)) {
            return;
        }
        let nb = &mut self.scratch.tmp;
        let a_next = &self.a[i + 1];
        for c in 0..k {
            for m in c..cols {
                let f = r_mat[c * cols + m];
                if f.re == 0.0 && f.im == 0.0 {
                    continue;
                }
                for s_idx in 0..2 {
                    let src_off = (m * 2 + s_idx) * dr_next;
                    let dst_off = (c * 2 + s_idx) * dr_next;
                    for r in 0..dr_next {
                        nb[dst_off + r] += f * a_next[src_off + r];
                    }
                }
            }
        }
        self.a[i] = q_mat;
        std::mem::swap(&mut self.a[i + 1], &mut self.scratch.tmp);
        self.dr[i] = k;
        self.dl[i + 1] = k;
        self.right_canonical = false;
    }

    /// Desplaza el centro de ortogonalidad un sitio hacia la izquierda (`i → i - 1`).
    /// Usa LQ de Householder cuando `record_bond == false` y SVD complejo solo si se requiere el espectro de Schmidt.
    fn move_center_left(&mut self, i: usize, record_bond: bool) {
        if i == 0 || i >= self.l {
            return;
        }
        let dl = self.dl[i];
        let cols = 2 * self.dr[i];
        let k = dl.min(cols);
        if k == 0 {
            return;
        }
        let dl_prev = self.dl[i - 1];
        let na_len = dl_prev * 2 * k;
        self.scratch.tmp.clear();
        if !crate::util::try_resize_vec(&mut self.scratch.tmp, na_len, cx(0.0, 0.0)) {
            return;
        }
        let a_prev = &self.a[i - 1];
        if record_bond {
            if self.a[i].iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
                if i - 1 < self.bond_s.len() {
                    self.bond_s[i - 1].fill(f64::NAN);
                }
                self.a[i - 1].fill(cx(f64::NAN, f64::NAN));
                self.right_canonical = false;
                return;
            }
            let (u, s, vt) = complex_svd(&self.a[i], dl, cols);
            let k_svd = s.len();
            if k_svd == 0 {
                return;
            }
            if i - 1 < self.bond_s.len() {
                let s_nrm = slice_real_norm(&s);
                let slot = &mut self.bond_s[i - 1];
                slot.clear();
                if s.iter().any(|v| !v.is_finite()) {
                    slot.resize(k_svd, f64::NAN);
                } else if s_nrm > 0.0 && s_nrm.is_finite() {
                    slot.extend(s.iter().map(|v| v / s_nrm));
                } else {
                    slot.resize(k_svd, 0.0);
                }
            }
            let na_svd_len = dl_prev * 2 * k_svd;
            if !crate::util::try_resize_vec(&mut self.scratch.tmp, na_svd_len, cx(0.0, 0.0)) {
                return;
            }
            self.scratch.tmp.truncate(na_svd_len);
            let na = &mut self.scratch.tmp;
            for l in 0..dl_prev {
                for s_idx in 0..2 {
                    let src_off = (l * 2 + s_idx) * dl;
                    let dst_off = (l * 2 + s_idx) * k_svd;
                    for c in 0..k_svd {
                        let sv = s[c];
                        let mut sum = cx(0.0, 0.0);
                        for m in 0..dl {
                            sum += a_prev[src_off + m] * u[m * k_svd + c];
                        }
                        na[dst_off + c] = sum * sv;
                    }
                }
            }
            self.a[i] = vt;
            std::mem::swap(&mut self.a[i - 1], &mut self.scratch.tmp);
            self.dl[i] = k_svd;
            self.dr[i - 1] = k_svd;
        } else {
            let (l_mat, q_mat) = lq_complex_thin(&self.a[i], dl, cols);
            if l_mat.len() != dl * k || q_mat.len() != k * cols {
                return;
            }
            let na = &mut self.scratch.tmp;
            for l in 0..dl_prev {
                for s_idx in 0..2 {
                    let src_off = (l * 2 + s_idx) * dl;
                    let dst_off = (l * 2 + s_idx) * k;
                    for c in 0..k {
                        let mut sum = cx(0.0, 0.0);
                        for m in c..dl {
                            sum += a_prev[src_off + m] * l_mat[m * k + c];
                        }
                        na[dst_off + c] = sum;
                    }
                }
            }
            self.a[i] = q_mat;
            std::mem::swap(&mut self.a[i - 1], &mut self.scratch.tmp);
            self.dl[i] = k;
            self.dr[i - 1] = k;
        }
        self.right_canonical = false;
    }

    /// Lleva el centro de ortogonalidad al sitio 0 (forma canónica derecha en `1..L`).
    fn right_canonicalize_to_zero(&mut self) {
        if self.l < 2 {
            self.right_canonical = true;
            return;
        }
        for i in (1..self.l).rev() {
            self.move_center_left(i, false);
        }
        self.right_canonical = true;
    }

    /// Puerta de dos sitios `u` (4 × 4, fila mayor, índice `2*s0 + s1`) en el enlace `(i, i + 1)`,
    /// con compresión SVD hasta `chi_max` y umbral relativo `tol`.
    /// Si `move_right` es `true`, deja el centro de ortogonalidad en `i + 1` (`U` en `i`, `S V†` en `i + 1`);
    /// si es `false`, deja el centro en `i` (`U S` en `i`, `V†` en `i + 1`).
    /// Si `renormalize` es `true` (tiempo imaginario), renormaliza `svals` en el enlace para impedir
    /// atenuación exponencial acumulada y colapso del rango de Schmidt.
    pub(crate) fn apply_two_site_dir(
        &mut self,
        i: usize,
        u: &[C; 16],
        chi_max: usize,
        tol: f64,
        move_right: bool,
        renormalize: bool,
    ) {
        if i + 1 >= self.l || chi_max == 0 {
            return;
        }
        let dl = self.dl[i];
        let dm = self.dr[i];
        let dr = self.dr[i + 1];
        let a0 = &self.a[i];
        let a1 = &self.a[i + 1];
        // Theta[l, s0, s1, r] = Σ_m A0[l, s0, m] A1[m, s1, r] reutilizando `scratch.th` (reserva falible)
        let Some(th_len) = dl.checked_mul(4).and_then(|v| v.checked_mul(dr)) else {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        };
        self.scratch.th.clear();
        if !crate::util::try_resize_vec(&mut self.scratch.th, th_len, cx(0.0, 0.0)) {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        }
        let th = &mut self.scratch.th;
        for l in 0..dl {
            for s0 in 0..2 {
                for m in 0..dm {
                    let v0 = a0[(l * 2 + s0) * dm + m];
                    if v0.re == 0.0 && v0.im == 0.0 {
                        continue;
                    }
                    for s1 in 0..2 {
                        let base1 = (m * 2 + s1) * dr;
                        let base_t = ((l * 2 + s0) * 2 + s1) * dr;
                        for r in 0..dr {
                            th[base_t + r] += v0 * a1[base1 + r];
                        }
                    }
                }
            }
        }
        // Aplicar U (4 × 4) sobre (s0, s1) y reordenar como matriz (dl * 2) × (2 * dr)
        let rows = dl * 2;
        let cols = 2 * dr;
        self.scratch.mat.clear();
        if !crate::util::try_resize_vec(&mut self.scratch.mat, th_len, cx(0.0, 0.0)) {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        }
        let mat = &mut self.scratch.mat;
        for l in 0..dl {
            for r in 0..dr {
                let mut x = [cx(0.0, 0.0); 4];
                for (s, xs) in x.iter_mut().enumerate() {
                    *xs = th[(l * 4 + s) * dr + r];
                }
                for out_s in 0..4 {
                    let mut val = cx(0.0, 0.0);
                    for (in_s, &xin) in x.iter().enumerate() {
                        val += u[out_s * 4 + in_s] * xin;
                    }
                    let s0 = out_s >> 1;
                    let s1 = out_s & 1;
                    mat[(l * 2 + s0) * cols + (s1 * dr + r)] = val;
                }
            }
        }
        if mat.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        }
        let (umat, svals, vt) = complex_svd(mat, rows, cols);
        let k_full = svals.len();
        if k_full == 0 {
            return;
        }
        if svals.iter().any(|v| !v.is_finite()) {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        }
        let s0_max = svals.first().copied().unwrap_or(0.0);
        let thresh = if s0_max > 0.0 && s0_max.is_finite() {
            tol * s0_max
        } else {
            f64::INFINITY
        };
        let mut chi = 0usize;
        for &sv in svals.iter().take(chi_max.min(k_full)) {
            if sv > thresh {
                chi += 1;
            }
        }
        chi = chi.max(1).min(k_full);
        let s_norm = slice_real_norm(&svals[..chi]);
        self.bond_s[i].clear();
        if !crate::util::try_resize_vec(&mut self.bond_s[i], chi, 0.0) {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        }
        if s_norm > 0.0 && s_norm.is_finite() {
            for (dst, &v) in self.bond_s[i].iter_mut().zip(&svals[..chi]) {
                *dst = v / s_norm;
            }
        }
        let norm_div = if renormalize && s_norm > 0.0 && s_norm.is_finite() {
            Some(s_norm)
        } else {
            None
        };
        let Some(len0) = dl.checked_mul(2).and_then(|v| v.checked_mul(chi)) else {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        };
        let Some(len1) = chi.checked_mul(2).and_then(|v| v.checked_mul(dr)) else {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        };
        if !crate::util::try_resize_vec(&mut self.a[i], len0, cx(0.0, 0.0))
            || !crate::util::try_resize_vec(&mut self.a[i + 1], len1, cx(0.0, 0.0))
        {
            self.bond_s[i].fill(f64::NAN);
            self.a[i].fill(cx(f64::NAN, f64::NAN));
            self.a[i + 1].fill(cx(f64::NAN, f64::NAN));
            self.right_canonical = false;
            return;
        }
        self.a[i].truncate(len0);
        self.a[i + 1].truncate(len1);
        let (left_slice, right_slice) = self.a.split_at_mut(i + 1);
        let na0 = &mut left_slice[i];
        let na1 = &mut right_slice[0];
        if move_right {
            for row in 0..rows {
                for c in 0..chi {
                    na0[row * chi + c] = umat[row * k_full + c];
                }
            }
            for c in 0..chi {
                let sv = match norm_div {
                    Some(d) => svals[c] / d,
                    None => svals[c],
                };
                for col in 0..cols {
                    na1[c * cols + col] = vt[c * cols + col] * sv;
                }
            }
        } else {
            for row in 0..rows {
                for c in 0..chi {
                    let sv = match norm_div {
                        Some(d) => svals[c] / d,
                        None => svals[c],
                    };
                    na0[row * chi + c] = umat[row * k_full + c] * sv;
                }
            }
            for c in 0..chi {
                for col in 0..cols {
                    na1[c * cols + col] = vt[c * cols + col];
                }
            }
        }
        self.dr[i] = chi;
        self.dl[i + 1] = chi;
        self.right_canonical = false;
    }

    /// Aplica una capa de enlaces (pares si `start == 0`, impares si `start == 1`) barriendo de
    /// izquierda a derecha desde centro `0` hasta centro `L − 1` en gauge canónico mixto óptimo.
    fn apply_bond_layer_lr(&mut self, start: usize, u: &[C; 16], chi_max: usize, tol: f64, renormalize: bool) {
        if self.l < 2 || chi_max == 0 {
            return;
        }
        let mut center = 0usize;
        for i in (start..(self.l - 1)).step_by(2) {
            while center < i {
                self.move_center_right(center);
                center += 1;
            }
            self.apply_two_site_dir(i, u, chi_max, tol, true, renormalize);
            center = i + 1;
        }
        while center + 1 < self.l {
            self.move_center_right(center);
            center += 1;
        }
    }

    /// Aplica una capa de enlaces (pares si `start == 0`, impares si `start == 1`) barriendo de
    /// derecha a izquierda desde centro `L − 1` hasta centro `0` en gauge canónico mixto óptimo.
    fn apply_bond_layer_rl(&mut self, start: usize, u: &[C; 16], chi_max: usize, tol: f64, renormalize: bool) {
        if self.l < 2 || chi_max == 0 {
            return;
        }
        let mut center = self.l - 1;
        let bonds: Vec<usize> = (start..(self.l - 1)).step_by(2).collect();
        for &i in bonds.iter().rev() {
            while center > i + 1 {
                self.move_center_left(center, false);
                center -= 1;
            }
            self.apply_two_site_dir(i, u, chi_max, tol, false, renormalize);
            center = i;
        }
        while center > 0 {
            self.move_center_left(center, false);
            center -= 1;
        }
    }

    /// Normaliza en el sitio derecho `L - 1` (asumiendo sitios `0..L-1` ya isométricos izquierdos
    /// tras un barrido LR) y barre una sola vez de derecha a izquierda hasta `0`, ahorrando la mitad
    /// de las SVD frente a `canonicalize_and_normalize()`. Restringido a `pub(crate)` para impedir
    /// invocaciones externas sobre estados no canónicos izquierdos.
    pub(crate) fn normalize_right_and_sweep_left(&mut self, store_bond_s: bool) -> f64 {
        if self.l == 0 {
            return 0.0;
        }
        let last = self.l - 1;
        let norm = vec_complex_norm(&self.a[last]);
        if norm > 0.0 && norm.is_finite() {
            for z in &mut self.a[last] {
                *z /= norm;
            }
        }
        for i in (1..self.l).rev() {
            self.move_center_left(i, store_bond_s);
        }
        let n0 = vec_complex_norm(&self.a[0]);
        if n0 > 0.0 && n0.is_finite() {
            for z in &mut self.a[0] {
                *z /= n0;
            }
        }
        self.right_canonical = true;
        norm
    }

    /// Normaliza el MPS canónicamente (barrido izquierda → derecha y derecha → izquierda),
    /// actualizando los valores singulares exactos de cada enlace para S_vN.
    pub fn canonicalize_and_normalize(&mut self) -> f64 {
        if self.l == 0 {
            return 0.0;
        }
        if self.l == 1 {
            let norm = vec_complex_norm(&self.a[0]);
            if norm > 0.0 && norm.is_finite() {
                for z in &mut self.a[0] {
                    *z /= norm;
                }
            }
            self.right_canonical = true;
            return norm;
        }
        // Barrido izquierda → derecha (QR vía SVD)
        for i in 0..(self.l - 1) {
            self.move_center_right(i);
        }
        // Norma en el último sitio
        let last = self.l - 1;
        let norm = vec_complex_norm(&self.a[last]);
        if norm > 0.0 && norm.is_finite() {
            for z in &mut self.a[last] {
                *z /= norm;
            }
        }
        // Barrido derecha → izquierda: obtiene los valores singulares exactos de Schmidt en cada enlace
        for i in (1..self.l).rev() {
            self.move_center_left(i, true);
        }
        // Normalizar sitio 0
        let n0 = vec_complex_norm(&self.a[0]);
        if n0 > 0.0 && n0.is_finite() {
            for z in &mut self.a[0] {
                *z /= n0;
            }
        }
        self.right_canonical = true;
        norm
    }

    /// Aplica el operador diagonal exacto de campo eléctrico cuantizado
    ///   exp(−α · Σ_{n=0}^{L−2} E_n²)   (α = i·dt·J en tiempo real; α = dτ·J en tiempo imaginario)
    /// mediante el MPO exacto de flujo eléctrico con cota por defecto `E_MAX = 4` (D = 9) y compresión *zip-up*.
    pub fn apply_schwinger_electric_mpo(&mut self, alpha: C, q_ext: &[i32], chi_max: usize, tol: f64) {
        let _ = self.apply_schwinger_electric_mpo_with_cutoff(alpha, q_ext, 4, chi_max, tol);
    }

    /// Aplica el MPO de flujo eléctrico con cota explícita `|E_n| ≤ e_max` (ampliada automáticamente si
    /// `q_ext` acumulado exige un flujo mayor, hasta 8). Devuelve el número de transiciones recortadas
    /// fuera de `[−e_lim, +e_lim]` para trazabilidad explícita.
    pub fn apply_schwinger_electric_mpo_with_cutoff(
        &mut self,
        alpha: C,
        q_ext: &[i32],
        e_max: i32,
        chi_max: usize,
        tol: f64,
    ) -> usize {
        self.apply_schwinger_electric_mpo_theta(alpha, q_ext, 0.0, e_max, chi_max, tol)
    }

    /// Extensión con ángulo topológico continuo `theta` (`E_n → E_n + θ/(2π)`) del MPO de flujo eléctrico
    /// `exp(−α · Σ_{n=0}^{L−2} (E_n + θ/(2π))²)` para estudiar el vacío θ en tiempo real o imaginario.
    pub fn apply_schwinger_electric_mpo_theta(
        &mut self,
        alpha: C,
        q_ext: &[i32],
        theta: f64,
        e_max: i32,
        chi_max: usize,
        tol: f64,
    ) -> usize {
        if self.l == 0 || q_ext.len() < self.l || chi_max == 0 {
            return 0;
        }
        #[cfg(target_arch = "wasm32")]
        let chi_max = chi_max.min(256);
        #[cfg(not(target_arch = "wasm32"))]
        let chi_max = chi_max.min(512);
        let poison_mps = |mps: &mut Mps| {
            // Restaurar invariantes dimensionales (dl == dr == 1, a[k].len() == 2) en todos los sitios
            // sin asignar memoria nueva en el caso común, evitando pánicos OOB en barridos posteriores.
            mps.dl.fill(1);
            mps.dr.fill(1);
            for t in &mut mps.a {
                if t.len() >= 2 {
                    t.truncate(2);
                    t.fill(cx(f64::NAN, f64::NAN));
                } else {
                    t.clear();
                    if t.try_reserve_exact(2).is_ok() {
                        t.resize(2, cx(f64::NAN, f64::NAN));
                    }
                }
            }
            for bs in &mut mps.bond_s {
                if !bs.is_empty() {
                    bs.truncate(1);
                    bs[0] = f64::NAN;
                } else if bs.try_reserve_exact(1).is_ok() {
                    bs.push(f64::NAN);
                }
            }
            mps.right_canonical = false;
        };
        if !alpha.re.is_finite() || !alpha.im.is_finite() || !theta.is_finite() {
            poison_mps(self);
            return 0;
        }
        let theta_shift = theta / (2.0 * std::f64::consts::PI);
        self.right_canonical = false;
        let mut q_cum = 0i32;
        let mut q_peak = 0i32;
        for &qe in q_ext.iter().take(self.l) {
            q_cum = q_cum.saturating_add(qe);
            q_peak = q_peak.max(q_cum.saturating_abs());
        }
        let e_lim = e_max.max(q_peak.saturating_add(2)).clamp(2, 8);
        let e_min = -e_lim;
        let d_flux = (2 * e_lim + 1) as usize;
        let mut clipped_flux = 0usize;

        self.scratch.c_rem.clear();
        self.scratch.c_rem.push(cx(1.0, 0.0)); // forma (chi_new=1, d_left=1, chi_old=1)
        let mut chi_new = 1usize;
        let mut d_left = 1usize;
        // En el sitio 0 solo entra el flujo E = 0 (un único estado)
        self.scratch.flux_buf.clear();
        self.scratch.flux_buf.push(0);

        let is_imag = alpha.re != 0.0;
        let mut next_flux: Vec<i32> = Vec::with_capacity(d_flux);
        for (i, &qe) in q_ext.iter().enumerate().take(self.l) {
            let chi_old = self.dl[i];
            let chi_next = self.dr[i];
            let is_last = i + 1 == self.l;
            let stag = if i.is_multiple_of(2) { 1i32 } else { -1i32 };
            let mut flux_map = [usize::MAX; 17];
            let d_right = if is_last {
                1usize
            } else {
                // Compacta sectores de flujo alcanzables en este enlace (evita columnas nulas en SVD).
                next_flux.clear();
                for s in 0..2usize {
                    let sz = if s == 0 { 1i32 } else { -1i32 };
                    let qi = i64::from((sz + stag) / 2) + i64::from(qe);
                    for &e_in in &self.scratch.flux_buf {
                        let e_out_i64 = i64::from(e_in) + qi;
                        if (i64::from(e_min)..=i64::from(e_lim)).contains(&e_out_i64) {
                            let e_out = e_out_i64 as i32;
                            let slot = (e_out - e_min) as usize;
                            if flux_map[slot] == usize::MAX {
                                flux_map[slot] = 0;
                                next_flux.push(e_out);
                            }
                        }
                    }
                }
                if next_flux.is_empty() {
                    next_flux.push(0);
                    1usize
                } else {
                    next_flux.sort_unstable();
                    for (idx, &ev) in next_flux.iter().enumerate() {
                        flux_map[(ev - e_min) as usize] = idx;
                    }
                    next_flux.len()
                }
            };
            let Some(rows) = chi_new.checked_mul(2) else {
                poison_mps(self);
                return clipped_flux;
            };
            let Some(cols) = d_right.checked_mul(chi_next) else {
                poison_mps(self);
                return clipped_flux;
            };
            let Some(tmat_len) = rows.checked_mul(cols) else {
                poison_mps(self);
                return clipped_flux;
            };
            self.scratch.tmat.clear();
            if !crate::util::try_resize_vec(&mut self.scratch.tmat, tmat_len, cx(0.0, 0.0)) {
                poison_mps(self);
                return clipped_flux;
            }
            self.scratch.tmat.truncate(tmat_len);

            let ai = &self.a[i];
            let c_rem = &self.scratch.c_rem;
            let tmat = &mut self.scratch.tmat;
            let rem_tol = (1e-15 * vec_complex_norm(c_rem)).max(f64::MIN_POSITIVE);
            let ai_tol = (1e-15 * vec_complex_norm(ai)).max(f64::MIN_POSITIVE);

            for s in 0..2usize {
                let sz = if s == 0 { 1i32 } else { -1i32 };
                // Carga escalonada exacta Q_i = ½(σ^z + (−1)^i) + q_ext,i (en i64 para evitar overflow ante q_ext extremo)
                let qi = i64::from((sz + stag) / 2) + i64::from(qe);
                for (el_idx, &e_in) in self.scratch.flux_buf.iter().enumerate() {
                    let e_out_i64 = i64::from(e_in) + qi;
                    if is_last {
                        // Exigimos carga total nula al final de la cadena abierta (E_{L-1} = 0)
                        if e_out_i64 != 0 {
                            continue;
                        }
                    } else if !(i64::from(e_min)..=i64::from(e_lim)).contains(&e_out_i64) {
                        // Solo contar recorte real si existe amplitud no nula entrando en este canal de flujo
                        let mut has_amp = false;
                        'check_clip: for a_idx in 0..chi_new {
                            for b_idx in 0..chi_old {
                                let cv = c_rem[(a_idx * d_left + el_idx) * chi_old + b_idx];
                                if cv.re.abs().max(cv.im.abs()) > rem_tol {
                                    let src_off = (b_idx * 2 + s) * chi_next;
                                    if ai[src_off..src_off + chi_next]
                                        .iter()
                                        .any(|z| z.re.abs().max(z.im.abs()) > ai_tol)
                                    {
                                        has_amp = true;
                                        break 'check_clip;
                                    }
                                }
                            }
                        }
                        if has_amp {
                            clipped_flux += 1;
                        }
                        continue;
                    }
                    let e_out = e_out_i64 as i32;
                    let er_idx = if is_last { 0 } else { flux_map[(e_out - e_min) as usize] };
                    let weight = if is_last {
                        cx(1.0, 0.0)
                    } else {
                        let e_eff = e_out as f64 + theta_shift;
                        (-alpha * (e_eff * e_eff)).exp()
                    };
                    for a_idx in 0..chi_new {
                        for b_idx in 0..chi_old {
                            let cv = c_rem[(a_idx * d_left + el_idx) * chi_old + b_idx];
                            if cv.re == 0.0 && cv.im == 0.0 {
                                continue;
                            }
                            let cw = cv * weight;
                            let row = a_idx * 2 + s;
                            let src_off = (b_idx * 2 + s) * chi_next;
                            let dst_off = row * cols + er_idx * chi_next;
                            for g in 0..chi_next {
                                tmat[dst_off + g] += cw * ai[src_off + g];
                            }
                        }
                    }
                }
            }

            if !self.scratch.tmat.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
                poison_mps(self);
                return clipped_flux;
            }

            if is_last {
                if is_imag {
                    let t_nrm = vec_complex_norm(&self.scratch.tmat);
                    if !t_nrm.is_finite() {
                        poison_mps(self);
                        return clipped_flux;
                    }
                    if t_nrm > 0.0 {
                        for z in &mut self.scratch.tmat {
                            *z /= t_nrm;
                        }
                    }
                }
                if !crate::util::try_resize_vec(&mut self.a[i], self.scratch.tmat.len(), cx(0.0, 0.0)) {
                    poison_mps(self);
                    return clipped_flux;
                }
                self.a[i].truncate(self.scratch.tmat.len());
                self.a[i].copy_from_slice(&self.scratch.tmat);
                self.dl[i] = chi_new;
                self.dr[i] = 1;
            } else {
                let (u, svals, vt) = complex_svd(&self.scratch.tmat, rows, cols);
                if !svals.iter().all(|v| v.is_finite())
                    || !u.iter().all(|z| z.re.is_finite() && z.im.is_finite())
                    || !vt.iter().all(|z| z.re.is_finite() && z.im.is_finite())
                {
                    poison_mps(self);
                    return clipped_flux;
                }
                let k_full = svals.len();
                let chi = if k_full == 0 {
                    // Mantener la consistencia dimensional de enlaces (dl/dr) incluso ante tensor nulo
                    self.a[i].clear();
                    self.scratch.next_rem.clear();
                    if !crate::util::try_resize_vec(&mut self.a[i], rows, cx(0.0, 0.0))
                        || !crate::util::try_resize_vec(&mut self.scratch.next_rem, cols, cx(0.0, 0.0))
                    {
                        poison_mps(self);
                        return clipped_flux;
                    }
                    self.a[i].truncate(rows);
                    self.scratch.next_rem.truncate(cols);
                    1usize
                } else {
                    let s_max = svals.first().copied().unwrap_or(0.0);
                    let thresh = if s_max > 0.0 && s_max.is_finite() {
                        tol * s_max
                    } else {
                        f64::INFINITY
                    };
                    let mut chi = 0usize;
                    for &sv in svals.iter().take(chi_max.min(k_full)) {
                        if sv > thresh {
                            chi += 1;
                        }
                    }
                    chi = chi.max(1).min(k_full);
                    let (Some(a_len), Some(rem_len)) = (rows.checked_mul(chi), chi.checked_mul(cols)) else {
                        poison_mps(self);
                        return clipped_flux;
                    };
                    if !crate::util::try_resize_vec(&mut self.a[i], a_len, cx(0.0, 0.0)) {
                        poison_mps(self);
                        return clipped_flux;
                    }
                    self.a[i].truncate(a_len);
                    let na = &mut self.a[i];
                    for r in 0..rows {
                        for c in 0..chi {
                            na[r * chi + c] = u[r * k_full + c];
                        }
                    }
                    // En tiempo imaginario normalizamos el remanente por enlace para evitar subdesbordamiento
                    // exponencial acumulado e^{-J dτ Σ E²} en cadenas largas con J grande.
                    let s_div = if is_imag {
                        let s_nrm = slice_real_norm(&svals[..chi]);
                        if s_nrm > 0.0 && s_nrm.is_finite() { Some(s_nrm) } else { None }
                    } else {
                        None
                    };
                    if !crate::util::try_resize_vec(&mut self.scratch.next_rem, rem_len, cx(0.0, 0.0)) {
                        poison_mps(self);
                        return clipped_flux;
                    }
                    self.scratch.next_rem.truncate(rem_len);
                    let next_rem = &mut self.scratch.next_rem;
                    for c in 0..chi {
                        let sv = match s_div {
                            Some(d) => svals[c] / d,
                            None => svals[c],
                        };
                        for col in 0..cols {
                            next_rem[c * cols + col] = vt[c * cols + col] * sv;
                        }
                    }
                    chi
                };
                self.dl[i] = chi_new;
                self.dr[i] = chi;
                chi_new = chi;
                d_left = d_right;
                self.scratch.flux_buf.clear();
                self.scratch.flux_buf.extend_from_slice(&next_flux);
                std::mem::swap(&mut self.scratch.c_rem, &mut self.scratch.next_rem);
            }
        }
        clipped_flux
    }

    /// Entropía de entrelazamiento de von Neumann S_vN(cut) = −Σ λ² ln λ² en el enlace `cut`.
    pub fn entanglement_entropy(&self, cut: usize) -> f64 {
        if self.bond_s.is_empty() {
            return 0.0;
        }
        crate::util::von_neumann_entropy_from_sv(&self.bond_s[cut.min(self.bond_s.len() - 1)], false)
    }

    /// Construye la cadena de entornos derechos `R[0..=L]` (compartida por `expect_sz` y `expect_xy_sum`).
    fn build_right_envs(&self) -> Vec<Vec<C>> {
        let mut r_env: Vec<Vec<C>> = vec![Vec::new(); self.l + 1];
        r_env[self.l] = vec![cx(1.0, 0.0)];
        let mut tmp: Vec<C> = Vec::new();
        for i in (0..self.l).rev() {
            let dl = self.dl[i];
            let dr = self.dr[i];
            let rn = &r_env[i + 1];
            let ai = &self.a[i];
            let mut cur = vec![cx(0.0, 0.0); dl * dl];
            for s in 0..2 {
                // tmp[l, r'] = Σ_r A[l, s, r] * R[r', r] (R en orden [bra, ket])
                tmp.clear();
                tmp.resize(dl * dr, cx(0.0, 0.0));
                for l in 0..dl {
                    for r in 0..dr {
                        let a_val = ai[(l * 2 + s) * dr + r];
                        if a_val.re == 0.0 && a_val.im == 0.0 {
                            continue;
                        }
                        for rp in 0..dr {
                            tmp[l * dr + rp] += a_val * rn[rp * dr + r];
                        }
                    }
                }
                for lp in 0..dl {
                    for l in 0..dl {
                        let mut sum = cx(0.0, 0.0);
                        for rp in 0..dr {
                            sum += ai[(lp * 2 + s) * dr + rp].conj() * tmp[l * dr + rp];
                        }
                        cur[lp * dl + l] += sum;
                    }
                }
            }
            r_env[i] = cur;
        }
        r_env
    }

    fn expect_sz_with_renv(&self, r_env: &[Vec<C>]) -> Vec<f64> {
        if self.l == 0 {
            return Vec::new();
        }
        let mut sz_out = vec![0.0f64; self.l];
        let mut l_env = vec![cx(1.0, 0.0)]; // dl[0] × dl[0] = 1 × 1
        let mut next_l: Vec<C> = Vec::new();
        let mut m1: Vec<C> = Vec::new();
        let mut nl_s: Vec<C> = Vec::new();
        let raw_norm2 = r_env[0][0].re;
        if !raw_norm2.is_finite() {
            return vec![f64::NAN; self.l];
        }
        let norm2 = raw_norm2.max(1e-30);
        for (i, sz_slot) in sz_out.iter_mut().enumerate() {
            let dl = self.dl[i];
            let dr = self.dr[i];
            let ai = &self.a[i];
            let rn = &r_env[i + 1];
            next_l.clear();
            next_l.resize(dr * dr, cx(0.0, 0.0));
            let mut exp_val = 0.0;
            for s in 0..2 {
                let sign = if s == 0 { 1.0 } else { -1.0 };
                // M[l', r] = Σ_l L[l', l] A[l, s, r]
                m1.clear();
                m1.resize(dl * dr, cx(0.0, 0.0));
                for lp in 0..dl {
                    for l in 0..dl {
                        let lv = l_env[lp * dl + l];
                        if lv.re == 0.0 && lv.im == 0.0 {
                            continue;
                        }
                        for r in 0..dr {
                            m1[lp * dr + r] += lv * ai[(l * 2 + s) * dr + r];
                        }
                    }
                }
                // next_l_s[r', r] = Σ_{l'} A*[l', s, r'] M[l', r] (orden lp -> rp -> r, stride 1 en r)
                nl_s.clear();
                nl_s.resize(dr * dr, cx(0.0, 0.0));
                for lp in 0..dl {
                    let a_off = (lp * 2 + s) * dr;
                    let m_row = &m1[lp * dr..(lp + 1) * dr];
                    for rp in 0..dr {
                        let ac = ai[a_off + rp].conj();
                        if ac.re == 0.0 && ac.im == 0.0 {
                            continue;
                        }
                        let dst_row = &mut nl_s[rp * dr..(rp + 1) * dr];
                        for (dst, &mv) in dst_row.iter_mut().zip(m_row) {
                            *dst += ac * mv;
                        }
                    }
                }
                for (dst, &src) in next_l[..dr * dr].iter_mut().zip(&nl_s[..dr * dr]) {
                    *dst += src;
                }
                // Tr(nl_s * rn^T) = Σ_{r',r} nl_s[r', r] * R[r', r]
                let mut tr = 0.0;
                for rp in 0..dr {
                    for r in 0..dr {
                        tr += (nl_s[rp * dr + r] * rn[rp * dr + r]).re;
                    }
                }
                exp_val += sign * tr;
            }
            *sz_slot = exp_val / norm2;
            std::mem::swap(&mut l_env, &mut next_l);
        }
        sz_out
    }

    /// Vía rápida de ⟨σ^z_i⟩ en forma canónica derecha (`R[i] = I` para `i >= 1`), evitando
    /// construir `r_env` en O(L χ³) y reutilizando búferes scratch.
    fn expect_sz_right_canonical(&self) -> Vec<f64> {
        if self.l == 0 {
            return Vec::new();
        }
        let norm = vec_complex_norm(&self.a[0]);
        if !norm.is_finite() {
            return vec![f64::NAN; self.l];
        }
        let norm2 = (norm * norm).max(1e-30);
        let mut sz_out = vec![0.0f64; self.l];
        let mut l_env = vec![cx(1.0, 0.0)];
        let mut m1: Vec<C> = Vec::new();
        let mut next_l: Vec<C> = Vec::new();
        for (i, sz_slot) in sz_out.iter_mut().enumerate() {
            let dl = self.dl[i];
            let dr = self.dr[i];
            let ai = &self.a[i];
            let need_next = i + 1 < self.l;
            if need_next {
                next_l.resize(dr * dr, cx(0.0, 0.0));
                next_l[..dr * dr].fill(cx(0.0, 0.0));
            }
            m1.resize(dl * dr, cx(0.0, 0.0));
            let mut exp_val = 0.0;
            for s in 0..2 {
                let sign = if s == 0 { 1.0 } else { -1.0 };
                m1[..dl * dr].fill(cx(0.0, 0.0));
                for lp in 0..dl {
                    for l in 0..dl {
                        let lv = l_env[lp * dl + l];
                        if lv.re == 0.0 && lv.im == 0.0 {
                            continue;
                        }
                        let a_off = (l * 2 + s) * dr;
                        let m_off = lp * dr;
                        for r in 0..dr {
                            m1[m_off + r] += lv * ai[a_off + r];
                        }
                    }
                }
                // Con R[i+1] = I, Tr(nl_s) = Σ_{lp, r} Re(A*[lp, s, r] · M[lp, r]) en O(dl·dr).
                let mut tr = 0.0;
                for lp in 0..dl {
                    let a_off = (lp * 2 + s) * dr;
                    let m_off = lp * dr;
                    for r in 0..dr {
                        tr += (ai[a_off + r].conj() * m1[m_off + r]).re;
                    }
                }
                exp_val += sign * tr;
                if need_next {
                    for lp in 0..dl {
                        let a_off = (lp * 2 + s) * dr;
                        let m_row = &m1[lp * dr..(lp + 1) * dr];
                        for rp in 0..dr {
                            let ac = ai[a_off + rp].conj();
                            if ac.re == 0.0 && ac.im == 0.0 {
                                continue;
                            }
                            let dst_row = &mut next_l[rp * dr..(rp + 1) * dr];
                            for (dst, &mv) in dst_row.iter_mut().zip(m_row) {
                                *dst += ac * mv;
                            }
                        }
                    }
                }
            }
            *sz_slot = exp_val / norm2;
            if need_next {
                std::mem::swap(&mut l_env, &mut next_l);
            }
        }
        sz_out
    }

    /// Vía rápida de Σ_{i=0}^{L-2} ⟨σ⁺_i σ⁻_{i+1} + h.c.⟩ en forma canónica derecha (`R[i] = I`).
    fn expect_xy_sum_right_canonical(&self) -> f64 {
        if self.l < 2 {
            return 0.0;
        }
        let norm = vec_complex_norm(&self.a[0]);
        if !norm.is_finite() {
            return f64::NAN;
        }
        let norm2 = (norm * norm).max(1e-30);
        let mut total = 0.0;
        let mut l_env = vec![cx(1.0, 0.0)];
        let mut tk: Vec<C> = Vec::new();
        let mut tb: Vec<C> = Vec::new();
        let mut lt: Vec<C> = Vec::new();
        let mut m1: Vec<C> = Vec::new();
        let mut next_l: Vec<C> = Vec::new();
        for i in 0..(self.l - 1) {
            let dl = self.dl[i];
            let dm = self.dr[i];
            let dr = self.dr[i + 1];
            let a0 = &self.a[i];
            let a1 = &self.a[i + 1];
            let ld = dl * dr;
            tk.resize(ld, cx(0.0, 0.0));
            tk[..ld].fill(cx(0.0, 0.0));
            tb.resize(ld, cx(0.0, 0.0));
            tb[..ld].fill(cx(0.0, 0.0));
            for l in 0..dl {
                for m in 0..dm {
                    let v0k = a0[(l * 2 + 1) * dm + m];
                    let v0b = a0[(l * 2) * dm + m];
                    if v0k.re != 0.0 || v0k.im != 0.0 {
                        for r in 0..dr {
                            tk[l * dr + r] += v0k * a1[(m * 2) * dr + r];
                        }
                    }
                    if v0b.re != 0.0 || v0b.im != 0.0 {
                        for r in 0..dr {
                            tb[l * dr + r] += v0b * a1[(m * 2 + 1) * dr + r];
                        }
                    }
                }
            }
            lt.resize(ld, cx(0.0, 0.0));
            lt[..ld].fill(cx(0.0, 0.0));
            for lp in 0..dl {
                for l in 0..dl {
                    let lv = l_env[lp * dl + l];
                    if lv.re == 0.0 && lv.im == 0.0 {
                        continue;
                    }
                    for r in 0..dr {
                        lt[lp * dr + r] += lv * tk[l * dr + r];
                    }
                }
            }
            // Con R[i+2] = I, Σ_{lp, rp, r} tb*[lp, rp] lt[lp, r] δ_{rp, r} = Σ_{lp, r} tb*[lp, r] lt[lp, r].
            let mut val = cx(0.0, 0.0);
            for k in 0..ld {
                val += tb[k].conj() * lt[k];
            }
            total += 2.0 * val.re;

            if i + 2 < self.l {
                next_l.resize(dm * dm, cx(0.0, 0.0));
                next_l[..dm * dm].fill(cx(0.0, 0.0));
                m1.resize(dl * dm, cx(0.0, 0.0));
                for s in 0..2 {
                    m1[..dl * dm].fill(cx(0.0, 0.0));
                    for lp in 0..dl {
                        for l in 0..dl {
                            let lv = l_env[lp * dl + l];
                            if lv.re == 0.0 && lv.im == 0.0 {
                                continue;
                            }
                            for r in 0..dm {
                                m1[lp * dm + r] += lv * a0[(l * 2 + s) * dm + r];
                            }
                        }
                    }
                    for lp in 0..dl {
                        let a_off = (lp * 2 + s) * dm;
                        let m_row = &m1[lp * dm..(lp + 1) * dm];
                        for rp in 0..dm {
                            let ac = a0[a_off + rp].conj();
                            if ac.re == 0.0 && ac.im == 0.0 {
                                continue;
                            }
                            let dst_row = &mut next_l[rp * dm..(rp + 1) * dm];
                            for (dst, &mv) in dst_row.iter_mut().zip(m_row) {
                                *dst += ac * mv;
                            }
                        }
                    }
                }
                std::mem::swap(&mut l_env, &mut next_l);
            }
        }
        total / norm2
    }

    /// Valores esperados locales ⟨σ^z_i⟩ en todos los sitios (requiere MPS normalizado).
    pub fn expect_sz(&self) -> Vec<f64> {
        if self.l == 0 {
            return Vec::new();
        }
        if self.right_canonical {
            return self.expect_sz_right_canonical();
        }
        let r_env = self.build_right_envs();
        self.expect_sz_with_renv(&r_env)
    }

    /// Energía exacta ⟨H_Schwinger⟩ evaluando el término cinético, de masa y eléctrico
    /// (fusiona ⟨σ^z_i⟩ dentro del barrido eléctrico reutilizando `l0` y evita reconstruir `r_env`
    /// cuando el MPS está en forma canónica derecha).
    pub fn schwinger_energy(&self, w: f64, m: f64, j_coup: f64, q_ext: &[i32]) -> (f64, Vec<f64>) {
        if self.l == 0 || q_ext.len() < self.l {
            return (0.0, Vec::new());
        }
        if self.l < 2 {
            let sz = self.expect_sz();
            let e_mass = 0.5 * m * sz[0];
            return (e_mass, Vec::new());
        }
        let (e_elec_sum, sz, e_kin) = if self.right_canonical {
            let (ee, sz) = self.expect_electric_sq_and_sz(q_ext, None);
            let ek = self.expect_xy_sum_right_canonical() * w;
            (ee, sz, ek)
        } else {
            let r_env = self.build_right_envs();
            let (ee, sz) = self.expect_electric_sq_and_sz(q_ext, Some(&r_env));
            let ek = self.expect_xy_sum_with_renv(&r_env) * w;
            (ee, sz, ek)
        };
        let mut e_mass = 0.0;
        let mut e_field = vec![0.0f64; self.l.saturating_sub(1)];
        let mut q_cum = 0.0;
        for (i, &szi) in sz.iter().enumerate() {
            let stag = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            e_mass += 0.5 * m * stag * szi;
            q_cum += 0.5 * (szi + stag) + q_ext[i] as f64;
            if i + 1 < self.l {
                e_field[i] = q_cum;
            }
        }
        let e_elec = e_elec_sum * j_coup;
        (e_kin + e_mass + e_elec, e_field)
    }

    /// Suma exacta Σ_{i=0}^{L-2} ⟨σ⁺_i σ⁻_{i+1} + σ⁻_i σ⁺_{i+1}⟩ = 2 Σ Re⟨σ⁺_i σ⁻_{i+1}⟩
    /// reutilizando los entornos derechos `r_env`.
    fn expect_xy_sum_with_renv(&self, r_env: &[Vec<C>]) -> f64 {
        if self.l < 2 {
            return 0.0;
        }
        let raw_norm2 = r_env[0][0].re;
        if !raw_norm2.is_finite() {
            return f64::NAN;
        }
        let norm2 = raw_norm2.max(1e-30);
        let mut total = 0.0;
        let mut l_env = vec![cx(1.0, 0.0)];
        let mut tk: Vec<C> = Vec::new();
        let mut tb: Vec<C> = Vec::new();
        let mut lt: Vec<C> = Vec::new();
        let mut next_l: Vec<C> = Vec::new();
        let mut m1: Vec<C> = Vec::new();
        for i in 0..(self.l - 1) {
            let dl = self.dl[i];
            let dm = self.dr[i];
            let dr = self.dr[i + 1];
            let a0 = &self.a[i];
            let a1 = &self.a[i + 1];
            let rn = &r_env[i + 2];
            // Por hermiticidad de L y R, ⟨σ⁻_i σ⁺_{i+1}⟩ = ⟨σ⁺_i σ⁻_{i+1}⟩* ⇒ 2·Re⟨01 ← 10⟩
            let dldr = dl * dr;
            tk.resize(dldr, cx(0.0, 0.0));
            tk[..dldr].fill(cx(0.0, 0.0));
            tb.resize(dldr, cx(0.0, 0.0));
            tb[..dldr].fill(cx(0.0, 0.0));
            for l in 0..dl {
                for m in 0..dm {
                    let v0k = a0[(l * 2 + 1) * dm + m];
                    let v0b = a0[(l * 2) * dm + m];
                    if v0k.re != 0.0 || v0k.im != 0.0 {
                        for r in 0..dr {
                            tk[l * dr + r] += v0k * a1[(m * 2) * dr + r];
                        }
                    }
                    if v0b.re != 0.0 || v0b.im != 0.0 {
                        for r in 0..dr {
                            tb[l * dr + r] += v0b * a1[(m * 2 + 1) * dr + r];
                        }
                    }
                }
            }
            // Σ_{l',l,r',r} L[l',l] tb*[l',r'] tk[l,r] R[r',r]
            lt.resize(dldr, cx(0.0, 0.0));
            lt[..dldr].fill(cx(0.0, 0.0));
            for lp in 0..dl {
                for l in 0..dl {
                    let lv = l_env[lp * dl + l];
                    if lv.re == 0.0 && lv.im == 0.0 {
                        continue;
                    }
                    for r in 0..dr {
                        lt[lp * dr + r] += lv * tk[l * dr + r];
                    }
                }
            }
            let mut val = cx(0.0, 0.0);
            for lp in 0..dl {
                for rp in 0..dr {
                    let bc = tb[lp * dr + rp].conj();
                    if bc.re == 0.0 && bc.im == 0.0 {
                        continue;
                    }
                    for r in 0..dr {
                        val += bc * lt[lp * dr + r] * rn[rp * dr + r];
                    }
                }
            }
            total += 2.0 * val.re;

            // Avanzar l_env al sitio i + 1 reutilizando `next_l` y `m1`
            let dm2 = dm * dm;
            next_l.resize(dm2, cx(0.0, 0.0));
            next_l[..dm2].fill(cx(0.0, 0.0));
            let dldm = dl * dm;
            m1.resize(dldm, cx(0.0, 0.0));
            for s in 0..2 {
                m1[..dldm].fill(cx(0.0, 0.0));
                for lp in 0..dl {
                    for l in 0..dl {
                        let lv = l_env[lp * dl + l];
                        if lv.re == 0.0 && lv.im == 0.0 {
                            continue;
                        }
                        for r in 0..dm {
                            m1[lp * dm + r] += lv * a0[(l * 2 + s) * dm + r];
                        }
                    }
                }
                for lp in 0..dl {
                    let a_off = (lp * 2 + s) * dm;
                    let m_row = &m1[lp * dm..(lp + 1) * dm];
                    for rp in 0..dm {
                        let ac = a0[a_off + rp].conj();
                        if ac.re == 0.0 && ac.im == 0.0 {
                            continue;
                        }
                        let dst_row = &mut next_l[rp * dm..(rp + 1) * dm];
                        for (dst, &mv) in dst_row.iter_mut().zip(m_row) {
                            *dst += ac * mv;
                        }
                    }
                }
            }
            std::mem::swap(&mut l_env, &mut next_l);
        }
        total / norm2
    }

    /// Suma exacta ⟨Σ_{n=0}^{L-2} E_n²⟩ y perfiles ⟨σ^z_i⟩ en un único barrido izquierdo
    /// (seguimiento de los momentos `(1, E, E²)` reutilizando `t0 = T_s(l0)` para evaluar ⟨σ^z_i⟩ sin
    /// un barrido O(L χ³) adicional).
    fn expect_electric_sq_and_sz(&self, q_ext: &[i32], r_env: Option<&[Vec<C>]>) -> (f64, Vec<f64>) {
        if self.l < 2 || q_ext.len() < self.l {
            return (0.0, vec![0.0; self.l]);
        }
        let raw_norm2 = match r_env {
            Some(re) => re[0][0].re,
            None => {
                let n = vec_complex_norm(&self.a[0]);
                n * n
            }
        };
        if !raw_norm2.is_finite() {
            return (f64::NAN, vec![f64::NAN; self.l]);
        }
        let norm2 = raw_norm2.max(1e-30);
        let mut sz_out = vec![0.0f64; self.l];
        let mut l0 = vec![cx(1.0, 0.0)];
        let mut l1 = vec![cx(0.0, 0.0)];
        let mut l2 = vec![cx(0.0, 0.0)];
        let mut lacc = vec![cx(0.0, 0.0)];
        let mut n0: Vec<C> = Vec::new();
        let mut n1: Vec<C> = Vec::new();
        let mut n2: Vec<C> = Vec::new();
        let mut nacc: Vec<C> = Vec::new();
        let mut m1: Vec<C> = Vec::new();
        let mut t0: Vec<C> = Vec::new();
        let mut t1: Vec<C> = Vec::new();
        let mut t2: Vec<C> = Vec::new();
        let mut tacc: Vec<C> = Vec::new();
        let transfer_s_into = |env: &[C], ai: &[C], dl: usize, dr: usize, s: usize, m1: &mut Vec<C>, out: &mut Vec<C>| {
            let dr2 = dr * dr;
            out.resize(dr2, cx(0.0, 0.0));
            out[..dr2].fill(cx(0.0, 0.0));
            if !env[..dl * dl].iter().any(|z| z.re != 0.0 || z.im != 0.0) {
                return;
            }
            m1.resize(dl * dr, cx(0.0, 0.0));
            m1[..dl * dr].fill(cx(0.0, 0.0));
            for lp in 0..dl {
                for l in 0..dl {
                    let ev = env[lp * dl + l];
                    if ev.re == 0.0 && ev.im == 0.0 {
                        continue;
                    }
                    let a_off = (l * 2 + s) * dr;
                    let m_off = lp * dr;
                    for r in 0..dr {
                        m1[m_off + r] += ev * ai[a_off + r];
                    }
                }
            }
            for lp in 0..dl {
                let a_off = (lp * 2 + s) * dr;
                let m_row = &m1[lp * dr..(lp + 1) * dr];
                for rp in 0..dr {
                    let ac = ai[a_off + rp].conj();
                    if ac.re == 0.0 && ac.im == 0.0 {
                        continue;
                    }
                    let dst_row = &mut out[rp * dr..(rp + 1) * dr];
                    for (dst, &mv) in dst_row.iter_mut().zip(m_row) {
                        *dst += ac * mv;
                    }
                }
            }
        };
        for (i, &qe_i) in q_ext.iter().enumerate().take(self.l) {
            let dl = self.dl[i];
            let dr = self.dr[i];
            let dr2 = dr * dr;
            let ai = &self.a[i];
            let stag = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            let qe = qe_i as f64;
            n0.resize(dr2, cx(0.0, 0.0));
            n0[..dr2].fill(cx(0.0, 0.0));
            n1.resize(dr2, cx(0.0, 0.0));
            n1[..dr2].fill(cx(0.0, 0.0));
            n2.resize(dr2, cx(0.0, 0.0));
            n2[..dr2].fill(cx(0.0, 0.0));
            nacc.resize(dr2, cx(0.0, 0.0));
            nacc[..dr2].fill(cx(0.0, 0.0));
            let mut sz_exp = 0.0;
            for s in 0..2 {
                let sz = if s == 0 { 1.0 } else { -1.0 };
                let q = 0.5 * (sz + stag) + qe;
                transfer_s_into(&l0, ai, dl, dr, s, &mut m1, &mut t0);
                // Reutilizar t0 = T_s(l0) para leer ⟨P_{s, i}⟩ = Tr(t0 · R[i+1]^T) en O(dr²) o O(dr).
                let tr_s = match r_env {
                    Some(re) => {
                        let rn = &re[i + 1];
                        let mut acc = 0.0;
                        for k in 0..dr2 {
                            acc += (t0[k] * rn[k]).re;
                        }
                        acc
                    }
                    None => {
                        let mut acc = 0.0;
                        for r in 0..dr {
                            acc += t0[r * dr + r].re;
                        }
                        acc
                    }
                };
                sz_exp += sz * tr_s;
                transfer_s_into(&l1, ai, dl, dr, s, &mut m1, &mut t1);
                transfer_s_into(&l2, ai, dl, dr, s, &mut m1, &mut t2);
                transfer_s_into(&lacc, ai, dl, dr, s, &mut m1, &mut tacc);
                let q2 = q * q;
                let two_q = 2.0 * q;
                for k in 0..dr2 {
                    n0[k] += t0[k];
                    n1[k] += t1[k] + t0[k] * q;
                    n2[k] += t2[k] + t1[k] * two_q + t0[k] * q2;
                    nacc[k] += tacc[k];
                }
            }
            sz_out[i] = sz_exp / norm2;
            if i + 1 < self.l {
                for (dst, &src) in nacc[..dr2].iter_mut().zip(&n2[..dr2]) {
                    *dst += src;
                }
            }
            std::mem::swap(&mut l0, &mut n0);
            std::mem::swap(&mut l1, &mut n1);
            std::mem::swap(&mut l2, &mut n2);
            std::mem::swap(&mut lacc, &mut nacc);
        }
        let e_elec = if !l0[0].re.is_finite() || !lacc[0].re.is_finite() {
            f64::NAN
        } else if l0[0].re > 0.0 {
            lacc[0].re / l0[0].re
        } else {
            0.0
        };
        (e_elec, sz_out)
    }
}

/// Puerta de dos sitios exp(−α · [w (σ⁺σ⁻ + σ⁻σ⁺) + Δ σ^z σ^z]).
/// En base {|00⟩, |01⟩, |10⟩, |11⟩}:
/// - |00⟩, |11⟩ tienen fase exp(−α Δ).
/// - Subespacio {|01⟩, |10⟩} tiene H = −Δ I + w σ_x.
pub(crate) fn xxz_gate(alpha: C, w: f64, delta: f64) -> [C; 16] {
    let mut u = [cx(0.0, 0.0); 16];
    let diag = (-alpha * delta).exp();
    let mid_p = (-alpha * (-delta + w)).exp();
    let mid_m = (-alpha * (-delta - w)).exp();
    let ch = (mid_p + mid_m) * 0.5;
    let sh = (mid_p - mid_m) * 0.5;
    u[0] = diag;
    u[15] = diag;
    u[5] = ch;
    u[6] = sh;
    u[9] = sh;
    u[10] = ch;
    u
}

/// Puerta de un sitio exp(−α · (m/2) · (−1)^i · σ^z).
fn mass_gate(alpha: C, m: f64, site: usize) -> [C; 4] {
    let sgn = if site.is_multiple_of(2) { 1.0 } else { -1.0 };
    let e_up = (-alpha * (0.5 * m * sgn)).exp();
    let e_dn = (alpha * (0.5 * m * sgn)).exp();
    [e_up, cx(0.0, 0.0), cx(0.0, 0.0), e_dn]
}

/// Un paso de Strang de 2º orden para el modelo de Schwinger cuántico en MPS con barridos
/// canónicos alternantes izquierda→derecha y derecha→izquierda para truncado SVD globalmente óptimo:
/// `alpha = i·dt` (tiempo real) o `alpha = dτ` (enfriamiento en tiempo imaginario).
fn schwinger_step(mps: &mut Mps, alpha: C, w: f64, m: f64, j_coup: f64, q_ext: &[i32], chi_max: usize) {
    let l = mps.l;
    if l < 2 || q_ext.len() < l || chi_max == 0 {
        return;
    }
    let half = alpha * 0.5;
    let u_even = xxz_gate(half, w, 0.0);
    let u_odd = xxz_gate(alpha, w, 0.0);
    // 1. Mitad de masa + mitad de campo eléctrico (conmutan: [H_m, H_elec] = 0)
    for i in 0..l {
        let g = mass_gate(half, m, i);
        mps.apply_one_site(i, &g);
    }
    let is_imag = alpha.re != 0.0;
    if j_coup.abs() > 0.0 {
        mps.right_canonicalize_to_zero();
        // Barrido 0 → L − 1 (deja centro en L − 1)
        mps.apply_schwinger_electric_mpo(half * j_coup, q_ext, chi_max, 1e-10);
        // 2. Núcleo palíndromo Strang O(dt²): even/2 (RL: L−1→0), odd (LR: 0→L−1), even/2 (RL: L−1→0)
        mps.apply_bond_layer_rl(0, &u_even, chi_max, 1e-10, is_imag);
        mps.apply_bond_layer_lr(1, &u_odd, chi_max, 1e-10, is_imag);
        mps.apply_bond_layer_rl(0, &u_even, chi_max, 1e-10, is_imag);
        // 3. Segunda mitad de campo eléctrico (centro ya está en 0 → L − 1)
        mps.apply_schwinger_electric_mpo(half * j_coup, q_ext, chi_max, 1e-10);
    } else {
        if is_imag {
            // En tiempo imaginario mass_gate no es unitaria: restauramos gauge canónico derecho antes de truncar
            mps.right_canonicalize_to_zero();
        }
        mps.apply_bond_layer_lr(0, &u_even, chi_max, 1e-10, is_imag);
        mps.apply_bond_layer_rl(1, &u_odd, chi_max, 1e-10, is_imag);
        mps.apply_bond_layer_lr(0, &u_even, chi_max, 1e-10, is_imag);
    }
    // 4. Segunda mitad de masa
    for i in 0..l {
        let g = mass_gate(half, m, i);
        mps.apply_one_site(i, &g);
    }
}

/// Calcula el estado fundamental del modelo de Schwinger cuántico en MPS con cargas externas ±1
/// separadas `dist` enlaces (dist = 0 ⇒ vacío sin cargas). Devuelve `(energía_fundamental, E_centro, S_vN_centro)`.
pub fn schwinger_ground_state(l: usize, w: f64, m: f64, j_coup: f64, dist: usize, chi_max: usize, cool_steps: usize) -> (f64, f64, f64) {
    if l < 2 || chi_max == 0 {
        return (0.0, 0.0, 0.0);
    }
    let l = l.min(64) & !1;
    let chi_max = chi_max.min(64);
    let cool_steps = cool_steps.min(200);
    let w = clamp_finite(w, 0.05, 5.0, 1.0);
    let m = clamp_finite(m, -5.0, 5.0, 0.2);
    let j_coup = clamp_finite(j_coup, 0.0, 10.0, 0.5);
    let mut q_ext = vec![0i32; l];
    if dist > 0 && dist < l {
        let xp = (l - dist) / 2;
        let xm = xp + dist;
        q_ext[xp] = 1;
        q_ext[xm] = -1;
    }
    let mut mps = Mps::neel_vacuum(l);
    // Enfriamiento en tiempo imaginario adaptativo (dτ grande → pequeño)
    for step in 0..cool_steps {
        let dtau = if step < cool_steps / 2 { 0.12 } else { 0.04 };
        schwinger_step(&mut mps, cx(dtau, 0.0), w, m, j_coup, &q_ext, chi_max);
        if m == 0.0 {
            // Sin término de masa no unitario, el centro de ortogonalidad ya está en L - 1.
            mps.normalize_right_and_sweep_left(step + 1 == cool_steps);
        } else {
            mps.canonicalize_and_normalize();
        }
    }
    let (energy, ef) = mps.schwinger_energy(w, m, j_coup, &q_ext);
    let mid = (l / 2).saturating_sub(1);
    let s_mid = mps.entanglement_entropy(mid);
    (energy, ef.get(mid).copied().unwrap_or(0.0), s_mid)
}

/// Parámetros de la evolución de rotura de cuerda en el modelo de Schwinger cuántico (MPS).
#[derive(Clone, Copy)]
pub struct SchwingerStringConfig {
    pub l: usize,
    pub w: f64,
    pub m: f64,
    pub j_coup: f64,
    pub dist: usize,
    pub chi_max: usize,
    pub dt: f64,
    pub steps: usize,
}

/// Evolución en tiempo real de la rotura cuántica de la cuerda en el modelo de Schwinger (MPS):
/// parte del estado de cuerda sin romper (vacío de Néel con cargas externas ±1 a distancia `dist`)
/// y registra en cada paso `[t, E_centro(t), S_vN_centro(t), E_total(t)]`.
pub fn schwinger_string_breaking_mps(cfg: SchwingerStringConfig) -> Vec<f64> {
    let SchwingerStringConfig { l, w, m, j_coup, dist, chi_max, dt, steps } = cfg;
    if l < 4 || chi_max == 0 {
        return vec![0.0; 8];
    }
    let l = l.min(64) & !1;
    let chi_max = chi_max.min(64);
    let steps = steps.min(500);
    let w = clamp_finite(w, 0.05, 5.0, 1.0);
    let m = clamp_finite(m, -5.0, 5.0, 0.2);
    let j_coup = clamp_finite(j_coup, 0.0, 10.0, 0.5);
    let dt = clamp_finite(dt, 0.005, 0.5, 0.05);
    let mut q_ext = vec![0i32; l];
    let d = dist.clamp(2, l - 2);
    let xp = (l - d) / 2;
    let xm = xp + d;
    q_ext[xp] = 1;
    q_ext[xm] = -1;
    let mut mps = Mps::neel_vacuum(l);
    let mid = l / 2 - 1;
    let (e0, ef0) = mps.schwinger_energy(w, m, j_coup, &q_ext);
    let mut e_min = ef0[mid];
    let mut s_max = 0.0f64;
    let mut series = Vec::with_capacity(4 * (steps + 1));
    series.extend_from_slice(&[0.0, ef0[mid], 0.0, e0]);
    for step in 1..=steps {
        schwinger_step(&mut mps, cx(0.0, dt), w, m, j_coup, &q_ext, chi_max);
        // En tiempo real `mass_gate` es unitaria y preserva la isometría izquierda con centro en L - 1.
        mps.normalize_right_and_sweep_left(true);
        let (en, ef) = mps.schwinger_energy(w, m, j_coup, &q_ext);
        let s_vn = mps.entanglement_entropy(mid);
        e_min = crate::util::min_propagating_nan(e_min, ef[mid]);
        s_max = crate::util::max_propagating_nan(s_max, s_vn);
        series.extend_from_slice(&[step as f64 * dt, ef[mid], s_vn, en]);
    }
    let e_final = series[series.len() - 1];
    let ef_final = series[series.len() - 3];
    let s_final = series[series.len() - 2];
    let n_pts = (series.len() / 4) as f64;
    // Cabecera: [E_centro_0, E_centro_min, E_centro_fin, S_vN_max, S_vN_fin, E_tot_0, E_tot_fin, n_pts, ...series]
    let mut out = vec![ef0[mid], e_min, ef_final, s_max, s_final, e0, e_final, n_pts];
    out.extend_from_slice(&series);
    out
}

/// Renormalización de la velocidad del frente de luz en una cadena cuántica de muchos cuerpos
/// interactuante (fermiones sin espín 1+1D / modelo XXZ con interacción vecina `delta` en MPS):
/// H = Σ [w (σ⁺_i σ⁻_{i+1} + h.c.) + Δ σ^z_i σ^z_{i+1}].
/// En el límite libre (Δ = 0) la velocidad de Fermi de red es v_F = 2w; con interacción repulsiva
/// Δ > 0, la solución exacta de Bethe da v_ren(Δ) = v_F · (π/2) · sin(γ)/γ con cos(γ) = Δ/(2w),
/// que supera v_F (renormalización de la velocidad límite por interacciones de muchos cuerpos).
/// Mide directamente el frente de luz del conmutador/perturbación local en el vacío interactuante MPS.
pub fn mps_interacting_lightcone(l: usize, w: f64, delta: f64, chi_max: usize, dt: f64, steps: usize) -> Vec<f64> {
    if l < 2 || steps < 2 || chi_max == 0 {
        return vec![0.0; 5];
    }
    let l = l.min(64) & !1;
    let chi_max = chi_max.min(64);
    let steps = steps.min(200);
    let w = clamp_finite(w, 0.05, 5.0, 1.0);
    let delta = clamp_finite(delta, -5.0, 5.0, 0.0);
    let dt = clamp_finite(dt, 0.005, 0.5, 0.05);
    // 1. Preparamos el estado fundamental interactuante (vacío a llenado mitad, Sz_tot = 0)
    let mut gs = Mps::neel_vacuum(l);
    for cool in 0..50 {
        let dtau = if cool < 25 { 0.08 } else { 0.03 };
        let u_even_im = xxz_gate(cx(0.5 * dtau, 0.0), w, delta);
        let u_odd_im = xxz_gate(cx(dtau, 0.0), w, delta);
        gs.apply_bond_layer_lr(0, &u_even_im, chi_max, 1e-10, true);
        gs.apply_bond_layer_rl(1, &u_odd_im, chi_max, 1e-10, true);
        gs.apply_bond_layer_lr(0, &u_even_im, chi_max, 1e-10, true);
        gs.normalize_right_and_sweep_left(cool == 49);
    }
    let sz_bg = gs.expect_sz();
    if !sz_bg.iter().all(|v| v.is_finite()) {
        return vec![f64::NAN; 5];
    }
    let s_gs = gs.entanglement_entropy(l / 2 - 1);

    // 2. Inyectamos una excitación fermiónica/espín localizada (σ⁺ si ⟨σ^z⟩ ≤ 0, σ⁻ si ⟨σ^z⟩ > 0)
    //    sobre el vacío interactuante y renormalizamos: evita aniquilar el sitio central cuando L % 4 == 2
    //    en fase de Néel y conserva exactamente Σ |Δ⟨σ^z_i⟩|/2 = 1 (frente de luz limpio).
    let center = l / 2;
    let (create_op, sign) = if sz_bg[center] <= 0.0 {
        ([cx(0.0, 0.0), cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0)], 1.0)
    } else {
        ([cx(0.0, 0.0), cx(0.0, 0.0), cx(1.0, 0.0), cx(0.0, 0.0)], -1.0)
    };
    gs.apply_one_site(center, &create_op);
    gs.canonicalize_and_normalize();

    // 3. Evolucionamos en tiempo real y medimos la expansión balística de Δn_i(t) = ½·sign·(⟨σ^z_i⟩ − ⟨σ^z_i⟩_vac)
    let u_even = xxz_gate(cx(0.0, 0.5 * dt), w, delta);
    let u_odd = xxz_gate(cx(0.0, dt), w, delta);
    let mut ts = Vec::with_capacity(steps);
    let mut radii = Vec::with_capacity(steps);
    let mut s_fin = s_gs;
    for step in 1..=steps {
        gs.apply_bond_layer_lr(0, &u_even, chi_max, 1e-10, false);
        gs.apply_bond_layer_rl(1, &u_odd, chi_max, 1e-10, false);
        gs.apply_bond_layer_lr(0, &u_even, chi_max, 1e-10, false);
        gs.normalize_right_and_sweep_left(step == steps);
        let sz = gs.expect_sz();
        if !sz.iter().all(|v| v.is_finite()) {
            return vec![f64::NAN; 5];
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for (i, (&szi, &bgi)) in sz.iter().zip(&sz_bg).enumerate() {
            let dn = crate::util::max_propagating_nan(0.5 * sign * (szi - bgi), 0.0);
            let dist = (i as f64 - center as f64).abs();
            num += dn * dist * dist;
            den += dn;
        }
        // En 1D para un paquete en el mar de Fermi libre, r_rms(t) = v_F·t/√2 ⇒ √2·r_rms mide v_F
        let r_eff = (2.0 * num / crate::util::max_propagating_nan(den, 1e-30)).sqrt();
        ts.push(step as f64 * dt);
        radii.push(r_eff);
        if step == steps {
            s_fin = gs.entanglement_entropy(l / 2 - 1);
        }
    }
    // Ajuste lineal de √2·r_rms(t) en la ventana balística (evitando el transitorio inicial y el borde)
    let i0 = (steps / 5).max(1).min(steps.saturating_sub(2));
    let i1 = (steps * 3 / 4).max(i0 + 2).min(steps);
    let (_, v_front) = crate::util::fit_linear(&ts[i0..i1], &radii[i0..i1]);
    // Predicción exacta de Bethe para la velocidad de Luttinger (solo fase gapless |Δ_XXZ| ≤ 1):
    // H = w (σ⁺σ⁻ + h.c.) + Δ σ^z σ^z = (w/2)(σ^x σ^x + σ^y σ^y) + Δ σ^z σ^z ⇒ Δ_XXZ = 2Δ/w, J = 2w
    // v_Bethe = J · (π/2) · sin(γ) / γ = w · π · sin(γ) / γ con cos(γ) = Δ_XXZ
    // (en Δ = 0 ⇒ γ = π/2 ⇒ v = 2w; en Δ = w/2 ⇒ γ → 0 ⇒ v = πw, des Cloizeaux–Pearson).
    // Para |Δ_XXZ| > 1 el sistema entra en fase con brecha (Néel/ferromagnética) y no aplica Luttinger (NaN).
    let d_xxz_raw = 2.0 * delta / w.max(1e-12);
    let v_bethe = if d_xxz_raw.abs() > 1.0 {
        f64::NAN
    } else {
        let gam = d_xxz_raw.clamp(-1.0, 1.0).acos();
        if gam < 1e-6 {
            w * std::f64::consts::PI
        } else {
            w * std::f64::consts::PI * gam.sin() / gam
        }
    };
    // [v_frente_medida, v_bethe, S_vacío, S_final, r_final]
    vec![v_front, v_bethe, s_gs, s_fin, *radii.last().unwrap_or(&0.0)]
}

/// Núcleo puro (sin estado de universo) para potencial estático quark-antiquark V(d) en MPS Schwinger.
pub fn run_mps_schwinger_confinement(l: usize, w: f64, m: f64, j_coup: f64, chi_max: usize) -> Vec<f64> {
    let n = l.clamp(8, 20) & !1;
    let chi = chi_max.clamp(4, 24);
    let wf = clamp_finite(w, 0.05, 5.0, 1.0);
    let mf = clamp_finite(m, -5.0, 5.0, 0.2);
    let jf = clamp_finite(j_coup, 0.0, 10.0, 0.5);
    let (e0, _, s0) = schwinger_ground_state(n, wf, mf, jf, 0, chi, 28);
    let (e2, _, _) = schwinger_ground_state(n, wf, mf, jf, 2, chi, 28);
    let (e4, ef4, s4) = schwinger_ground_state(n, wf, mf, jf, 4, chi, 28);
    let d6 = 6.min(n - 2);
    let (e6, _, _) = schwinger_ground_state(n, wf, mf, jf, d6, chi, 28);
    vec![e0, e2 - e0, e4 - e0, e6 - e0, s0, s4, ef4]
}

/// Núcleo puro (sin estado de universo) para rotura cuántica de cuerda en tiempo real (MPS Schwinger).
#[allow(clippy::too_many_arguments)]
pub fn run_mps_schwinger_string_breaking(
    l: usize,
    w: f64,
    m: f64,
    j_coup: f64,
    dist: usize,
    chi_max: usize,
    dt: f64,
    steps: usize,
) -> Vec<f64> {
    let n = l.clamp(8, 20) & !1;
    let chi = chi_max.clamp(4, 24);
    let st = steps.clamp(5, 200);
    let wf = clamp_finite(w, 0.05, 5.0, 1.0);
    let mf = clamp_finite(m, -5.0, 5.0, 0.2);
    let jf = clamp_finite(j_coup, 0.0, 10.0, 0.5);
    let dtf = clamp_finite(dt, 0.01, 0.2, 0.05);
    schwinger_string_breaking_mps(SchwingerStringConfig {
        l: n,
        w: wf,
        m: mf,
        j_coup: jf,
        dist,
        chi_max: chi,
        dt: dtf,
        steps: st,
    })
}

/// Núcleo puro (sin estado de universo) para velocidad del cono de luz interactuante XXZ/Thirring en MPS.
pub fn run_mps_interacting_velocity(l: usize, w: f64, delta: f64, chi_max: usize, dt: f64, steps: usize) -> Vec<f64> {
    let n = l.clamp(10, 24) & !1;
    let chi = chi_max.clamp(6, 24);
    let st = steps.clamp(10, 80);
    let wf = clamp_finite(w, 0.05, 5.0, 1.0);
    let df = clamp_finite(delta, -5.0, 5.0, 0.0);
    let dtf = clamp_finite(dt, 0.02, 0.2, 0.05);
    mps_interacting_lightcone(n, wf, df, chi, dtf, st)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 15 (QFT de muchos cuerpos en 1+1D con MPS): potencial estático quark-antiquark V(d)
    /// del modelo de Schwinger cuántico (QED 1+1D con campo eléctrico cuantizado y ley de Gauss exacta).
    /// Devuelve `[E0(d=0), V(2)=E(2)−E0, V(4)=E(4)−E0, V(6)=E(6)−E0, S_vN(d=0), S_vN(d=4), E_centro(d=4)]` en cadena de L sitios.
    pub fn mps_schwinger_confinement(&self, l: u32, w: f32, m: f32, j_coup: f32, chi_max: u32) -> Vec<f64> {
        run_mps_schwinger_confinement(l as usize, w as f64, m as f64, j_coup as f64, chi_max as usize)
    }

    /// Fase 15 (QFT de muchos cuerpos en 1+1D con MPS): rotura cuántica de la cuerda en tiempo real
    /// del modelo de Schwinger con cargas ±1 a distancia `dist`.
    /// Devuelve `[E_c0, E_c_min, E_c_fin, S_vN_max, S_vN_fin, E_tot_0, E_tot_fin, n_pts, t, E_c, S_vN, E_tot, …]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mps_schwinger_string_breaking(&self, l: u32, w: f32, m: f32, j_coup: f32, dist: u32, chi_max: u32, dt: f32, steps: u32) -> Vec<f64> {
        run_mps_schwinger_string_breaking(
            l as usize,
            w as f64,
            m as f64,
            j_coup as f64,
            dist as usize,
            chi_max as usize,
            dt as f64,
            steps as usize,
        )
    }

    /// Fase 15 (MPS interactuante 1+1D): mide la velocidad del cono de luz de una excitación local
    /// sobre el vacío interactuante del modelo XXZ/Thirring con acoplamiento `delta`.
    /// Devuelve [v_frente, v_bethe, S_vacío, S_final, r_final].
    pub fn mps_interacting_velocity(&self, l: u32, w: f32, delta: f32, chi_max: u32, dt: f32, steps: u32) -> Vec<f64> {
        run_mps_interacting_velocity(l as usize, w as f64, delta as f64, chi_max as usize, dt as f64, steps as usize)
    }
}
