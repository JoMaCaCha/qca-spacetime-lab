//! Sistemas cuánticos abiertos de pocos modos (Fase 14): ecuaciones maestras GKLS/Lindblad
//! exactas en f64 para contrastar los límites del campo medio clásico del universo principal.
//!
//! 1. **Falso vacío y bloqueo cuántico (Cosmic Lockdown)** — Christie, Joo, Kaplanek, Vennin y
//!    Wands (*JCAP* 09, 2026, 125): pozo doble asimétrico $V(\phi) = \lambda(\phi^2 - v^2)^2 - \epsilon\phi$
//!    en base de autoestados de energía truncada, comparando partícula clásica (atrapada),
//!    túnel unitario ($\gamma = 0$) y supresión de Zenón cuántico bajo decoherencia Lindblad.
//! 2. **Función de Wigner $W(q,p)$ y negatividad no gaussiana** — Ireland y Vennin (*JCAP* 07,
//!    2026, 042): evolución Lindblad en base de Fock con compresión paramétrica, términos cúbicos
//!    y cuárticos, desfase y baño térmico; verifica el teorema de Hudson ($\mathcal{N}_W = 0$ para
//!    estados puros gaussianos, régimen de TWA), el crecimiento de $\mathcal{N}_W > 0$ con no
//!    gaussianidad y la supresión exponencial de la coherencia por decoherencia térmica.
//! 3. **Diagnósticos de *Reverse Physics* (Carcassi, Landini, Thrien y Aidala, 2026):**
//!    - Límite clásico de alta entropía (*Physica Scripta*, arXiv:2411.00972): entropía exacta de
//!      von Neumann $S_{\text{vN}}(\rho)$, supresión de $\mathcal{N}_W(S_{\text{vN}}) \to 0$ y
//!      convergencia de la entropía clásica de espacio de fases $S_{\text{Wig}} \to S_{\text{vN}}$.
//!    - Patología topológica de la norma $L^2$ de Hilbert frente a observables no acotados
//!      ($\Delta\langle H\rangle$, distancia de Wasserstein $W_1^{(q)}$ y norma de grafo $H^1$).
//!    - Medida proyectiva no selectiva (regla de Lüders con degeneración) como equilibración de
//!      Lindblad frente al control unitario reversible de entropía constante.

use crate::linalg::expm_c64;
use crate::util::{clamp_finite, cx};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use wasm_bindgen::prelude::*;

type C = Complex<f64>;

pub struct OpenQuantum {
    pub wigner: Vec<f64>,
    pub wigner_n: usize,
    pub wigner_lim: f64,
}

impl Default for OpenQuantum {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenQuantum {
    pub fn new() -> Self {
        OpenQuantum { wigner: Vec::new(), wigner_n: 0, wigner_lim: 4.0 }
    }
}

/// Producto de matrices cuadradas complejas m × m (fila mayor) escribiendo en `out`.
fn mat_mul_into(a: &[C], b: &[C], m: usize, out: &mut [C]) {
    let Some(n2) = m.checked_mul(m) else {
        return;
    };
    if a.len() < n2 || b.len() < n2 || out.len() < n2 {
        return;
    }
    out[..n2].fill(cx(0.0, 0.0));
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use crate::sun::simd_c64;
        use core::arch::wasm32::*;
        for i in 0..m {
            let out_row = &mut out[i * m..(i + 1) * m];
            for k in 0..m {
                let aik = a[i * m + k];
                if aik.re == 0.0 && aik.im == 0.0 {
                    continue;
                }
                let a_re = f64x2_splat(aik.re);
                let a_im = f64x2(-aik.im, aik.im);
                let b_row = &b[k * m..(k + 1) * m];
                for (dst, bj_ref) in out_row.iter_mut().zip(b_row.iter()) {
                    let bj = simd_c64::load(bj_ref);
                    let bj_sw = i64x2_shuffle::<1, 0>(bj, bj);
                    let acc = simd_c64::load(dst);
                    let prod = f64x2_add(f64x2_mul(a_re, bj), f64x2_mul(a_im, bj_sw));
                    simd_c64::store(dst, f64x2_add(acc, prod));
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..m {
            for k in 0..m {
                let aik = a[i * m + k];
                if aik.re == 0.0 && aik.im == 0.0 {
                    continue;
                }
                for j in 0..m {
                    out[i * m + j] += aik * b[k * m + j];
                }
            }
        }
    }
}

/// Producto de matriz real `a` (`m × m`) por matriz compleja `b` (`m × m`) escribiendo en `out`.
/// Orden `i-k-j` contiguo por filas; reduce a la mitad multiplicaciones y ancho de banda frente a `mat_mul_into`.
fn mat_mul_real_cx_into(a: &[f64], b: &[C], m: usize, out: &mut [C]) {
    let Some(n2) = m.checked_mul(m) else {
        return;
    };
    if a.len() < n2 || b.len() < n2 || out.len() < n2 {
        return;
    }
    out[..n2].fill(cx(0.0, 0.0));
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use crate::sun::simd_c64;
        use core::arch::wasm32::*;
        for i in 0..m {
            let out_row = &mut out[i * m..(i + 1) * m];
            let a_row = &a[i * m..(i + 1) * m];
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let a_v = f64x2_splat(aik);
                let b_row = &b[k * m..(k + 1) * m];
                for (dst, bj_ref) in out_row.iter_mut().zip(b_row.iter()) {
                    let acc = simd_c64::load(dst);
                    let bj = simd_c64::load(bj_ref);
                    simd_c64::store(dst, f64x2_add(acc, f64x2_mul(a_v, bj)));
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..m {
            let out_row = &mut out[i * m..(i + 1) * m];
            let a_row = &a[i * m..(i + 1) * m];
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = &b[k * m..(k + 1) * m];
                for (dst, &bj) in out_row.iter_mut().zip(b_row.iter()) {
                    dst.re += aik * bj.re;
                    dst.im += aik * bj.im;
                }
            }
        }
    }
}

/// Producto de matriz compleja `a` (`m × m`) por matriz real `b` (`m × m`) escribiendo en `out`.
/// Orden `i-k-j` contiguo por filas en `b` y `out`.
fn mat_mul_cx_real_into(a: &[C], b: &[f64], m: usize, out: &mut [C]) {
    let Some(n2) = m.checked_mul(m) else {
        return;
    };
    if a.len() < n2 || b.len() < n2 || out.len() < n2 {
        return;
    }
    out[..n2].fill(cx(0.0, 0.0));
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use crate::sun::simd_c64;
        use core::arch::wasm32::*;
        for i in 0..m {
            let out_row = &mut out[i * m..(i + 1) * m];
            let a_row = &a[i * m..(i + 1) * m];
            for (k, &aik) in a_row.iter().enumerate() {
                if aik.re == 0.0 && aik.im == 0.0 {
                    continue;
                }
                let a_v = simd_c64::load(&aik);
                let b_row = &b[k * m..(k + 1) * m];
                for (dst, &bkj) in out_row.iter_mut().zip(b_row.iter()) {
                    let acc = simd_c64::load(dst);
                    simd_c64::store(dst, f64x2_add(acc, f64x2_mul(a_v, f64x2_splat(bkj))));
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..m {
            let out_row = &mut out[i * m..(i + 1) * m];
            let a_row = &a[i * m..(i + 1) * m];
            for (k, &aik) in a_row.iter().enumerate() {
                if aik.re == 0.0 && aik.im == 0.0 {
                    continue;
                }
                let b_row = &b[k * m..(k + 1) * m];
                for (dst, &bkj) in out_row.iter_mut().zip(b_row.iter()) {
                    dst.re += aik.re * bkj;
                    dst.im += aik.im * bkj;
                }
            }
        }
    }
}

/// Cota superior rigurosa de la norma espectral `‖A‖₂ ≤ ‖A‖_∞ = máx_i Σ_j |A_{ij}|`
/// para una matriz compleja hermítica `m × m` (teorema de los círculos de Gershgorin).
fn hermitian_op_norm_bound(a: &[C], m: usize) -> f64 {
    let mut max_row = 0.0f64;
    for i in 0..m {
        let mut row_sum = 0.0f64;
        for j in 0..m {
            let z = a[i * m + j];
            row_sum += z.re.hypot(z.im);
        }
        if !row_sum.is_finite() {
            return f64::INFINITY;
        }
        max_row = max_row.max(row_sum);
    }
    max_row
}

/// Producto de matrices cuadradas complejas m × m (fila mayor).
fn mat_mul(a: &[C], b: &[C], m: usize) -> Vec<C> {
    let mut out = vec![cx(0.0, 0.0); m * m];
    mat_mul_into(a, b, m, &mut out);
    out
}

/// Adjunta A† de una matriz compleja m × m.
fn mat_dag(a: &[C], m: usize) -> Vec<C> {
    let mut out = vec![cx(0.0, 0.0); m * m];
    for i in 0..m {
        for j in 0..m {
            out[j * m + i] = a[i * m + j].conj();
        }
    }
    out
}

/// Producto `A · B†` de matrices cuadradas `m × m` sabiendo que el resultado es hermítico
/// (p. ej. `K ρ K†` o `K† M K`). Recorre filas contiguas de `A` y `B` y solo evalúa el triángulo
/// superior `j ≥ i`, reduciendo los flops a la mitad y garantizando hermiticidad exacta.
fn mat_mul_dag_hermitian_into(a: &[C], b: &[C], m: usize, out: &mut [C]) {
    let Some(n2) = m.checked_mul(m) else {
        return;
    };
    if a.len() < n2 || b.len() < n2 || out.len() < n2 {
        return;
    }
    for i in 0..m {
        let a_row = &a[i * m..(i + 1) * m];
        for j in i..m {
            let b_row = &b[j * m..(j + 1) * m];
            let mut acc = cx(0.0, 0.0);
            for (&ai, &bj) in a_row.iter().zip(b_row.iter()) {
                acc += ai * bj.conj();
            }
            if i == j {
                out[i * m + i] = cx(acc.re, 0.0);
            } else {
                out[i * m + j] = acc;
                out[j * m + i] = acc.conj();
            }
        }
    }
}

/// Buffers temporales y tablas `√n` / `√((n+1)/2)` reutilizables para evitar asignaciones de heap
/// y productos densos O(N³) sobre operadores de Fock bandeados/diagonales.
struct LindbladScratch {
    t1: Vec<C>,
    t2: Vec<C>,
    sqrt_n: Vec<f64>,
    q_sub: Vec<f64>,
}

impl LindbladScratch {
    fn new(m: usize) -> Self {
        let sqrt_n: Vec<f64> = (0..=m).map(|k| (k as f64).sqrt()).collect();
        let q_sub: Vec<f64> = (0..m.saturating_sub(1))
            .map(|k| ((k + 1) as f64 * 0.5).sqrt())
            .collect();
        Self {
            t1: vec![cx(0.0, 0.0); m * m],
            t2: vec![cx(0.0, 0.0); m * m],
            sqrt_n,
            q_sub,
        }
    }
}

/// Estructura dispersa del operador de salto de Lindblad en base de Fock.
#[derive(Clone, Copy)]
enum JumpKind {
    /// Aniquilación `a`: `(a X a†)_{ij} = √((i+1)(j+1)) X_{i+1,j+1}` (O(N²)).
    Annihilate,
    /// Creación `a†`: `(a† X a)_{ij} = √(i·j) X_{i-1,j-1}` (O(N²)).
    Create,
    /// Cuadratura de posición `q = (a + a†)/√2` tridiagonal real simétrica (O(N²)).
    PositionQ,
}

/// Operador de salto de Lindblad en base de Fock con tasa `rate` y `L†L` precomputado.
#[derive(Clone, Copy)]
struct LindbladJump<'a> {
    kind: JumpKind,
    ldag_l: &'a [C],
    rate: f64,
}

/// Suma `rate · L X L†` (o su dual `rate · L† X L` si `dual == true`) en `dst` en tiempo O(N²).
fn add_jump_action(
    src: &[C],
    dst: &mut [C],
    kind: JumpKind,
    rate: f64,
    dual: bool,
    m: usize,
    sc: &mut LindbladScratch,
) {
    if !rate.is_finite() || rate <= 0.0 || m == 0 {
        return;
    }
    match (kind, dual) {
        (JumpKind::Annihilate, false) | (JumpKind::Create, true) => {
            // (a X a†)_{ij} = √((i+1)(j+1)) X_{i+1, j+1}
            for i in 0..m.saturating_sub(1) {
                let scale_i = rate * sc.sqrt_n[i + 1];
                let src_row = &src[(i + 1) * m..];
                let dst_row = &mut dst[i * m..];
                for j in 0..m.saturating_sub(1) {
                    dst_row[j] += src_row[j + 1] * (scale_i * sc.sqrt_n[j + 1]);
                }
            }
        }
        (JumpKind::Create, false) | (JumpKind::Annihilate, true) => {
            // (a† X a)_{ij} = √(i·j) X_{i-1, j-1}
            for i in 1..m {
                let scale_i = rate * sc.sqrt_n[i];
                let src_row = &src[(i - 1) * m..];
                let dst_row = &mut dst[i * m..];
                for j in 1..m {
                    dst_row[j] += src_row[j - 1] * (scale_i * sc.sqrt_n[j]);
                }
            }
        }
        (JumpKind::PositionQ, _) => {
            // q† = q tridiagonal real: primero t1 = q · src, luego dst += rate · (t1 · q)
            let last = m - 1;
            for i in 0..m {
                let t1_row = &mut sc.t1[i * m..(i + 1) * m];
                if i > 0 && i < last {
                    let sm = sc.q_sub[i - 1];
                    let sp = sc.q_sub[i];
                    let row_m = &src[(i - 1) * m..i * m];
                    let row_p = &src[(i + 1) * m..(i + 2) * m];
                    for ((d, &vm), &vp) in t1_row.iter_mut().zip(row_m).zip(row_p) {
                        *d = vm * sm + vp * sp;
                    }
                } else if i == 0 && last > 0 {
                    let sp = sc.q_sub[0];
                    let row_p = &src[m..2 * m];
                    for (d, &vp) in t1_row.iter_mut().zip(row_p) {
                        *d = vp * sp;
                    }
                } else if i == last && last > 0 {
                    let sm = sc.q_sub[last - 1];
                    let row_m = &src[(last - 1) * m..last * m];
                    for (d, &vm) in t1_row.iter_mut().zip(row_m) {
                        *d = vm * sm;
                    }
                } else {
                    t1_row.fill(cx(0.0, 0.0));
                }
            }
            for i in 0..m {
                let t1_row = &sc.t1[i * m..(i + 1) * m];
                let dst_row = &mut dst[i * m..(i + 1) * m];
                for j in 0..m {
                    let mut v = cx(0.0, 0.0);
                    if j > 0 {
                        v += t1_row[j - 1] * sc.q_sub[j - 1];
                    }
                    if j < last {
                        v += t1_row[j + 1] * sc.q_sub[j];
                    }
                    dst_row[j] += v * rate;
                }
            }
        }
    }
}

/// Aplica el disipador de Lindblad γ · (L ρ L† − ½ {L†L, ρ}) en `drho`, explotando la estructura
/// dispersa de `L` y la hermiticidad de `ρ` y `L†L` (`(ρ L†L)_{ij} = (L†L ρ)_{ji}^*`).
fn add_lindblad_term(rho: &[C], jump: LindbladJump<'_>, m: usize, drho: &mut [C], sc: &mut LindbladScratch) {
    let LindbladJump { kind, ldag_l, rate } = jump;
    if !rate.is_finite() || rate <= 0.0 {
        return;
    }
    add_jump_action(rho, drho, kind, rate, false, m, sc);
    let half_rate = 0.5 * rate;
    match kind {
        JumpKind::Annihilate => {
            // L†L = a†a = diag(0, 1, ..., m-1)
            for i in 0..m {
                let di = i as f64;
                for j in 0..m {
                    drho[i * m + j] -= rho[i * m + j] * (half_rate * (di + j as f64));
                }
            }
        }
        JumpKind::Create => {
            // L†L = aa† = diag(1, 2, ..., m-1, 0) en base truncada de Fock
            for i in 0..m {
                let di = if i + 1 < m { (i + 1) as f64 } else { 0.0 };
                for j in 0..m {
                    let dj = if j + 1 < m { (j + 1) as f64 } else { 0.0 };
                    drho[i * m + j] -= rho[i * m + j] * (half_rate * (di + dj));
                }
            }
        }
        JumpKind::PositionQ => {
            // L†L = q² hermítica real: {q², ρ}_{ij} = (q² ρ)_{ij} + (q² ρ)_{ji}^*
            mat_mul_into(ldag_l, rho, m, &mut sc.t1);
            for i in 0..m {
                for j in 0..m {
                    let anti = sc.t1[i * m + j] + sc.t1[j * m + i].conj();
                    drho[i * m + j] -= anti * half_rate;
                }
            }
        }
    }
}

/// Hermitiza in-place una matriz cuadrada `m × m` para suprimir deriva de redondeo `O(1e-16)`.
fn hermitize_mat(mat: &mut [C], m: usize) {
    for i in 0..m {
        mat[i * m + i].im = 0.0;
        for j in (i + 1)..m {
            let avg = (mat[i * m + j] + mat[j * m + i].conj()) * 0.5;
            mat[i * m + j] = avg;
            mat[j * m + i] = avg.conj();
        }
    }
}

/// Superoperador de saltos completamente positivo `J(X) = Σ_k γ_k L_k X L_k†` en tiempo O(N²).
fn apply_jump_superop(src: &[C], dst: &mut [C], jumps: &[LindbladJump<'_>], m: usize, sc: &mut LindbladScratch) {
    let n2 = m * m;
    dst[..n2].fill(cx(0.0, 0.0));
    for jump in jumps {
        add_jump_action(src, dst, jump.kind, jump.rate, false, m, sc);
    }
}

/// Superoperador adjunto de saltos `J†(X) = Σ_k γ_k L_k† X L_k` (dual de Heisenberg) en tiempo O(N²).
fn apply_jump_dual_superop(src: &[C], dst: &mut [C], jumps: &[LindbladJump<'_>], m: usize, sc: &mut LindbladScratch) {
    let n2 = m * m;
    dst[..n2].fill(cx(0.0, 0.0));
    for jump in jumps {
        add_jump_action(src, dst, jump.kind, jump.rate, true, m, sc);
    }
}

/// Norma infinito `‖A − I‖_∞ = máx_i Σ_j |(A − I)_{ij}|`.
fn dist_from_id_inf_norm(a: &[C], m: usize) -> f64 {
    let mut max_row = 0.0f64;
    for i in 0..m {
        let mut row = 0.0f64;
        for j in 0..m {
            let mut z = a[i * m + j];
            if i == j {
                z.re -= 1.0;
            }
            row += z.re.hypot(z.im);
        }
        if !row.is_finite() {
            return f64::INFINITY;
        }
        max_row = max_row.max(row);
    }
    max_row
}

/// Calcula la raíz cuadrada inversa hermítica `R^{-1/2}` mediante Newton–Schulz
/// `Y_{k+1} = ½ Y_k (3 I − Y_k R Y_k)` cuando `‖R − I‖_∞ ≤ 0.25`.
/// Devuelve `None` si el paso `h` es demasiado grande o la iteración no converge a `< 1e-11`.
fn inv_sqrt_hermitian_near_id(r: &[C], m: usize, sc: &mut LindbladScratch) -> Option<Vec<C>> {
    let n2 = m * m;
    let init_err = dist_from_id_inf_norm(r, m);
    if !init_err.is_finite() || init_err > 0.25 {
        return None;
    }
    let mut y = vec![cx(0.0, 0.0); n2];
    for i in 0..m {
        y[i * m + i] = cx(1.0, 0.0);
    }
    for _ in 0..12 {
        mat_mul_into(r, &y, m, &mut sc.t1);
        mat_mul_into(&y, &sc.t1, m, &mut sc.t2);
        let err = dist_from_id_inf_norm(&sc.t2, m);
        if !err.is_finite() {
            return None;
        }
        if err < 1e-13 {
            return Some(y);
        }
        for i in 0..m {
            for j in 0..m {
                let idx = i * m + j;
                sc.t2[idx] = if i == j { cx(3.0, 0.0) - sc.t2[idx] } else { -sc.t2[idx] };
            }
        }
        mat_mul_into(&y, &sc.t2, m, &mut sc.t1);
        for (dst, &src) in y.iter_mut().zip(&sc.t1[..n2]) {
            *dst = src * 0.5;
        }
        hermitize_mat(&mut y, m);
    }
    mat_mul_into(r, &y, m, &mut sc.t1);
    mat_mul_into(&y, &sc.t1, m, &mut sc.t2);
    let final_err = dist_from_id_inf_norm(&sc.t2, m);
    if final_err.is_finite() && final_err < 1e-11 && y.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        Some(y)
    } else {
        None
    }
}

/// Entrada cacheada de operadores de Kraus `(K₀, K_in)` para un tamaño de paso `h` concreto.
struct CptpStepSlot {
    cached_h: f64,
    is_diag: bool,
    k0_diag: Vec<C>,
    k_in_diag: Vec<C>,
    k0: Vec<C>,
    k_in: Vec<C>,
}

impl CptpStepSlot {
    fn new(nf: usize) -> Self {
        let nf2 = nf * nf;
        Self {
            cached_h: -1.0,
            is_diag: false,
            k0_diag: vec![cx(0.0, 0.0); nf],
            k_in_diag: vec![cx(0.0, 0.0); nf],
            k0: vec![cx(0.0, 0.0); nf2],
            k_in: vec![cx(0.0, 0.0); nf2],
        }
    }

    #[inline]
    fn matches(&self, step_h: f64) -> bool {
        self.cached_h > 0.0 && (step_h - self.cached_h).abs() <= 1e-15 * step_h.max(1.0)
    }
}

/// Integrador GKLS/Lindblad de 2.º orden **exactamente CPTP** (completamente positivo y preservador
/// de traza a precisión de máquina) basado en la forma de Kraus simetrizada:
///   `Φ̃(h)(ρ) = K₀ [ ρ₁ + h J(ρ₁) + (h²/2) J²(ρ₁) ] K₀†`,   `ρ₁ = K_in ρ K_in†`,
/// con `K₀ = exp(−i (h/2) H − (h/4) Σ γ_k L_k†L_k)` y `K_in = K₀ R(h)^{-1/2}` donde
/// `R(h) = Φ†(h)(I) = I + O(h³)` normaliza el canal en el dual de Heisenberg (`Σ M_μ† M_μ = I`).
/// Mantiene un caché LRU de 2 tamaños de paso (`h` principal + subpaso residual) para evitar
/// recomputar `expm_c64` y Newton–Schulz en cambios de segmento temporal.
struct CptpLindbladStepper {
    nf: usize,
    slots: [CptpStepSlot; 2],
    active: usize,
    gen: Vec<C>,
    rho1: Vec<C>,
    j1: Vec<C>,
    j2: Vec<C>,
    mix: Vec<C>,
    #[cfg(test)]
    prepare_recomputes: usize,
}

impl CptpLindbladStepper {
    fn new(nf: usize) -> Self {
        let nf2 = nf * nf;
        Self {
            nf,
            slots: [CptpStepSlot::new(nf), CptpStepSlot::new(nf)],
            active: 0,
            gen: vec![cx(0.0, 0.0); nf2],
            rho1: vec![cx(0.0, 0.0); nf2],
            j1: vec![cx(0.0, 0.0); nf2],
            j2: vec![cx(0.0, 0.0); nf2],
            mix: vec![cx(0.0, 0.0); nf2],
            #[cfg(test)]
            prepare_recomputes: 0,
        }
    }

    fn prepare(
        &mut self,
        step_h: f64,
        h_op: Option<&[C]>,
        jumps: &[LindbladJump<'_>],
        sc: &mut LindbladScratch,
    ) -> bool {
        if self.slots[self.active].matches(step_h) {
            return true;
        }
        let other = 1 - self.active;
        if self.slots[other].matches(step_h) {
            self.active = other;
            return true;
        }
        let dst = if self.slots[self.active].cached_h <= 0.0 {
            self.active
        } else {
            other
        };
        // Invalidar la ranura destino antes de sobrescribir sus búferes para impedir falsos
        // *cache hits* con operadores de Kraus híbridos si el paso falla a mitad de `prepare`.
        self.slots[dst].cached_h = -1.0;
        self.slots[dst].is_diag = false;
        #[cfg(test)]
        {
            self.prepare_recomputes += 1;
        }
        let nf = self.nf;
        let nf2 = nf * nf;
        self.gen.fill(cx(0.0, 0.0));
        if let Some(h_mat) = h_op {
            for (g, &hv) in self.gen.iter_mut().zip(h_mat) {
                *g += cx(0.0, -0.5 * step_h) * hv;
            }
        }
        for jump in jumps {
            if !jump.rate.is_finite() || jump.rate <= 0.0 {
                continue;
            }
            let c = -0.25 * step_h * jump.rate;
            for (g, &ll) in self.gen.iter_mut().zip(jump.ldag_l) {
                *g += ll * c;
            }
        }

        // Vía rápida exacta O(N²) cuando el generador efectivo es diagonal y solo hay saltos a / a†
        // (conservan la diagonalidad de R(h) = Φ†(h)(I) y evitan expm_c64 y Newton–Schulz densos).
        let jumps_preserve_diag = jumps
            .iter()
            .all(|jp| !jp.rate.is_finite() || jp.rate <= 0.0 || !matches!(jp.kind, JumpKind::PositionQ));
        let gen_is_diag = jumps_preserve_diag && (0..nf).all(|i| {
            (0..nf).all(|j| i == j || (self.gen[i * nf + j].re == 0.0 && self.gen[i * nf + j].im == 0.0))
        });
        if gen_is_diag {
            let mut rate_down = 0.0f64;
            let mut rate_up = 0.0f64;
            for jp in jumps {
                if !jp.rate.is_finite() || jp.rate <= 0.0 {
                    continue;
                }
                match jp.kind {
                    JumpKind::Annihilate => rate_down += jp.rate,
                    JumpKind::Create => rate_up += jp.rate,
                    JumpKind::PositionQ => {}
                }
            }
            let mut a0 = vec![0.0f64; nf];
            let slot = &mut self.slots[dst];
            for (i, a0_i) in a0.iter_mut().enumerate().take(nf) {
                let kv = self.gen[i * nf + i].exp();
                if !(kv.re.is_finite() && kv.im.is_finite()) {
                    return false;
                }
                slot.k0_diag[i] = kv;
                *a0_i = kv.norm_sqr();
            }
            let apply_diag_dual = |src: &[f64], dst_v: &mut [f64]| {
                for (i, d) in dst_v.iter_mut().enumerate().take(nf) {
                    let mut v = 0.0;
                    if i > 0 && rate_down > 0.0 {
                        v += rate_down * (i as f64) * src[i - 1];
                    }
                    if i + 1 < nf && rate_up > 0.0 {
                        v += rate_up * ((i + 1) as f64) * src[i + 1];
                    }
                    *d = v;
                }
            };
            let mut a1 = vec![0.0f64; nf];
            let mut a2 = vec![0.0f64; nf];
            apply_diag_dual(&a0, &mut a1);
            apply_diag_dual(&a1, &mut a2);
            let h2_half = 0.5 * step_h * step_h;
            for i in 0..nf {
                let r_ii = a0[i] * (a0[i] + step_h * a1[i] + h2_half * a2[i]);
                if !r_ii.is_finite() || r_ii <= 0.0 || (r_ii - 1.0).abs() > 0.25 {
                    return false;
                }
                let kin = slot.k0_diag[i] / r_ii.sqrt();
                if !(kin.re.is_finite() && kin.im.is_finite()) {
                    return false;
                }
                slot.k_in_diag[i] = kin;
            }
            slot.is_diag = true;
            slot.cached_h = step_h;
            self.active = dst;
            return true;
        }

        let k0 = expm_c64(&self.gen, nf);
        if k0.len() != nf2 || !k0.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            return false;
        }
        let k0_dag = mat_dag(&k0, nf);
        // R(h) = K₀† [ A₀ + h J†(A₀) + (h²/2) J†(J†(A₀)) ] K₀ con A₀ = K₀† K₀
        mat_mul_dag_hermitian_into(&k0_dag, &k0_dag, nf, &mut self.rho1);
        apply_jump_dual_superop(&self.rho1, &mut self.j1, jumps, nf, sc);
        apply_jump_dual_superop(&self.j1, &mut self.j2, jumps, nf, sc);
        let h2_half = 0.5 * step_h * step_h;
        for (((m_slot, &a0), &a1), &a2) in self
            .mix
            .iter_mut()
            .zip(&self.rho1)
            .zip(&self.j1)
            .zip(&self.j2)
        {
            *m_slot = a0 + a1 * step_h + a2 * h2_half;
        }
        mat_mul_into(&k0_dag, &self.mix, nf, &mut sc.t1);
        mat_mul_dag_hermitian_into(&sc.t1, &k0_dag, nf, &mut self.rho1);
        let Some(r_inv_sqrt) = inv_sqrt_hermitian_near_id(&self.rho1, nf, sc) else {
            return false;
        };
        let slot = &mut self.slots[dst];
        mat_mul_into(&k0, &r_inv_sqrt, nf, &mut slot.k_in);
        if !slot.k_in.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            return false;
        }
        slot.k0 = k0;
        slot.is_diag = false;
        slot.cached_h = step_h;
        self.active = dst;
        true
    }

    fn step(&mut self, rho: &[C], cand: &mut [C], step_h: f64, jumps: &[LindbladJump<'_>], sc: &mut LindbladScratch) {
        let nf = self.nf;
        let h2_half = 0.5 * step_h * step_h;
        let slot = &self.slots[self.active];
        if slot.is_diag {
            for i in 0..nf {
                let ki = slot.k_in_diag[i];
                for j in i..nf {
                    let v = ki * rho[i * nf + j] * slot.k_in_diag[j].conj();
                    if i == j {
                        self.rho1[i * nf + i] = cx(v.re, 0.0);
                    } else {
                        self.rho1[i * nf + j] = v;
                        self.rho1[j * nf + i] = v.conj();
                    }
                }
            }
            apply_jump_superop(&self.rho1, &mut self.j1, jumps, nf, sc);
            apply_jump_superop(&self.j1, &mut self.j2, jumps, nf, sc);
            for i in 0..nf {
                let k0i = slot.k0_diag[i];
                for j in i..nf {
                    let idx = i * nf + j;
                    let m_ij = self.rho1[idx] + self.j1[idx] * step_h + self.j2[idx] * h2_half;
                    let v = k0i * m_ij * slot.k0_diag[j].conj();
                    if i == j {
                        cand[idx] = cx(v.re, 0.0);
                    } else {
                        cand[idx] = v;
                        cand[j * nf + i] = v.conj();
                    }
                }
            }
            return;
        }
        // ρ₁ = K_in ρ K_in† (hermítica: solo triángulo superior en el segundo producto)
        mat_mul_into(&slot.k_in, rho, nf, &mut sc.t1);
        mat_mul_dag_hermitian_into(&sc.t1, &slot.k_in, nf, &mut self.rho1);
        // mix = ρ₁ + h J(ρ₁) + (h²/2) J(J(ρ₁))
        apply_jump_superop(&self.rho1, &mut self.j1, jumps, nf, sc);
        apply_jump_superop(&self.j1, &mut self.j2, jumps, nf, sc);
        for (((dst, &r1), &v1), &v2) in self
            .mix
            .iter_mut()
            .zip(&self.rho1)
            .zip(&self.j1)
            .zip(&self.j2)
        {
            *dst = r1 + v1 * step_h + v2 * h2_half;
        }
        // cand = K₀ mix K₀† (hermítica exacta sin pasada extra de hermitización)
        mat_mul_into(&slot.k0, &self.mix, nf, &mut sc.t1);
        mat_mul_dag_hermitian_into(&sc.t1, &slot.k0, nf, cand);
    }
}

#[cfg(test)]
pub(crate) fn test_cptp_two_slot_cache_recomputes() -> usize {
    let nf = 8usize;
    let fock = FockBasisOps::new(nf);
    let jumps = [
        LindbladJump { kind: JumpKind::PositionQ, ldag_l: &fock.q2, rate: 0.2 },
        LindbladJump { kind: JumpKind::Annihilate, ldag_l: &fock.n_op, rate: 0.15 },
    ];
    let mut sc = LindbladScratch::new(nf);
    let mut stepper = CptpLindbladStepper::new(nf);
    for k in 0..40 {
        let h = if k % 2 == 0 { 0.02 } else { 0.007 };
        assert!(stepper.prepare(h, Some(&fock.n_op), &jumps, &mut sc));
    }
    stepper.prepare_recomputes
}


mod reverse_physics;
mod vacuum;
mod wigner;

pub use reverse_physics::{
    run_proper_time_superoscillation, run_reverse_physics_high_entropy_limit,
    run_reverse_physics_hilbert_topology, run_reverse_physics_lindblad_measurement,
};
#[allow(unused_imports)]
pub(crate) use reverse_physics::{
    build_bounded_lattice_bath_spectrum, eval_lattice_survival, lorentz_cutoff_one_minus_a,
    lorentz_cutoff_survival, two_branch_lorentz_p_exc,
};
pub use vacuum::{run_false_vacuum_lockdown, run_false_vacuum_lockdown_typed, DoubleWellConfig, FalseVacuumResult};
pub use wigner::{run_wigner_open_oscillator, WignerOscConfig};
#[allow(unused_imports)]
pub(crate) use wigner::{eval_wigner_grid, von_neumann_entropy_hermitian};
#[cfg(test)]
use wigner::FockBasisOps;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 14 (Christie et al., JCAP 2026): túnel de falso vacío en pozo doble asimétrico
    /// V(φ) = λ(φ² − v²)² − ε·φ bajo decoherencia de Lindblad.
    /// `monitor_kind`: 0 = desfase lineal sin corte IR (L = √(2γ)·φ, incluye calentamiento térmico a γ alto);
    /// 1 = entorno frío con corte IR por debajo de la barrera (L = √(2γ)·Π_sub φ Π_sub, bloqueo de Zenón puro).
    /// Devuelve `[p_true_final, p_true_max, p_true_mean, purity_final, max_trace_err,
    /// e_init, v_barrier, classical_crosses, e_final, n_pts, t0, p0, pur0, …]`.
    #[allow(clippy::too_many_arguments)]
    pub fn false_vacuum_lockdown(&mut self, lambda: f32, v: f32, eps: f32, hbar: f32, gamma_dec: f32, monitor_kind: u32, t_max: f32, steps: u32) -> Vec<f64> {
        let lam = clamp_finite(lambda as f64, 0.05, 5.0, 0.5);
        let vv = clamp_finite(v as f64, 0.5, 3.0, 1.0);
        let ee = clamp_finite(eps as f64, -1.0, 1.0, 0.0);
        let hb = clamp_finite(hbar as f64, 0.1, 2.0, 0.5);
        let gd = clamp_finite(gamma_dec as f64, 0.0, 50.0, 0.0);
        let tm = clamp_finite(t_max as f64, 0.5, 100.0, 10.0);
        let st = (steps as usize).clamp(50, 8000);
        run_false_vacuum_lockdown(DoubleWellConfig {
            lambda: lam,
            v: vv,
            eps: ee,
            hbar: hb,
            gamma_dec: gd,
            monitor_kind,
            t_max: tm,
            steps: st,
        })
    }
}

impl QuantumSpacetimeUniverse {
    /// Longitud del búfer legado (solo compatibilidad en pruebas nativas).
    pub fn open_quantum_out_len(&self) -> u32 {
        0
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 14 (Ireland y Vennin, JCAP 2026; Carcassi et al., 2026): oscilador abierto en base de
    /// Fock con compresión ξ, no gaussianidad g₃ q³ + g₄ q⁴, desfase γ_φ y baño térmico (γ_th, n_th).
    /// `init_kind`: 0 = vacío, 1 = coherente |α₀⟩, 2 = gato (|α₀⟩ + |−α₀⟩)/√N.
    /// Devuelve `[w_neg, w_min, purity, var_q, var_p, w_norm, trace_err, edge_prob,
    /// mean_n, s_vn, s_wig_pos]` y guarda la rejilla 2D de W(q, p) en `wigner_grid_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub fn wigner_open_oscillator(
        &mut self,
        omega: f32,
        xi: f32,
        g3: f32,
        g4: f32,
        gamma_phi: f32,
        gamma_th: f32,
        n_th: f32,
        init_kind: u32,
        alpha0: f32,
        t_max: f32,
        steps: u32,
        grid_n: u32,
        lim: f32,
    ) -> Vec<f64> {
        let gn = (grid_n as usize).clamp(16, 96);
        let lm = clamp_finite(lim as f64, 2.0, 8.0, 4.0);
        let (summary, grid) = run_wigner_open_oscillator(WignerOscConfig {
            omega: clamp_finite(omega as f64, 0.0, 20.0, 1.0),
            xi: clamp_finite(xi as f64, -5.0, 5.0, 0.0),
            g3: clamp_finite(g3 as f64, -2.0, 2.0, 0.0),
            g4: clamp_finite(g4 as f64, -2.0, 2.0, 0.0),
            gamma_phi: clamp_finite(gamma_phi as f64, 0.0, 20.0, 0.0),
            gamma_th: clamp_finite(gamma_th as f64, 0.0, 20.0, 0.0),
            n_th: clamp_finite(n_th as f64, 0.0, 10.0, 0.0),
            init_kind,
            alpha0: clamp_finite(alpha0 as f64, -4.0, 4.0, 0.0),
            t_max: clamp_finite(t_max as f64, 0.0, 40.0, 1.0),
            steps: (steps as usize).clamp(1, 4000),
            grid_n: gn,
            lim: lm,
        });
        self.batch.oq.wigner = grid;
        self.batch.oq.wigner_n = gn;
        self.batch.oq.wigner_lim = lm;
        summary
    }

    /// Diagnóstico de Reverse Physics (Carcassi, Landini y Aidala, arXiv:2411.00972):
    /// barrido del límite clásico de alta entropía sobre un gato de Schrödinger en baño térmico.
    pub fn reverse_physics_high_entropy_limit(&self, alpha0: f32, gamma_th: f32, n_th: f32) -> Vec<f64> {
        run_reverse_physics_high_entropy_limit(alpha0 as f64, gamma_th as f64, n_th as f64)
    }

    /// Diagnóstico de Reverse Physics (Carcassi, Thrien y Aidala, quant-ph 2026):
    /// patología topológica de la norma L² de Hilbert frente a Δ⟨H⟩, W_1^(q) y norma de grafo H¹.
    pub fn reverse_physics_hilbert_topology(&self) -> Vec<f64> {
        run_reverse_physics_hilbert_topology()
    }

    /// Diagnóstico de Reverse Physics (Carcassi, Thrien y Aidala, quant-ph 2026):
    /// medida proyectiva no selectiva con degeneración (regla de Lüders) como equilibración de
    /// Lindblad frente al control unitario reversible.
    pub fn reverse_physics_lindblad_measurement(&self, gamma: f32, t_max: f32) -> Vec<f64> {
        run_reverse_physics_lindblad_measurement(gamma as f64, t_max as f64)
    }

    /// Puntero a la última rejilla 2D de W(q, p) (grid_n × grid_n, filas en p y columnas en q).
    pub fn wigner_grid_ptr(&self) -> *const f64 {
        crate::util::slice_ptr_or_null(&self.batch.oq.wigner)
    }

    /// Lado N de la rejilla N × N de W(q, p).
    pub fn wigner_grid_size(&self) -> u32 {
        self.batch.oq.wigner_n as u32
    }

    /// Prioridad 2 (Aharonov y Elitzur, arXiv:2611.12971): superoscilación de tiempo propio,
    /// frontera no-Markoviana en el tiempo de memoria τ_c = 1/Λ, baño unitario de red 1D de
    /// espectro estrictamente acotado (2 ramas vs N ramas de Berry) y control Markoviano Lindblad.
    pub fn proper_time_superoscillation(&self, lambda_ratio: f32, n_multi: u32) -> Vec<f64> {
        let lr = clamp_finite(lambda_ratio as f64, 100.0, 1.0e6, 1.0e4);
        let nm = (n_multi as usize).clamp(6, 12);
        run_proper_time_superoscillation(lr, nm)
    }
}
