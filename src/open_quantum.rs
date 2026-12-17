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

use crate::linalg::{diag_sym_tridiag, expm_c64, hermitian_eigvals, jacobi_symmetric};
use crate::util::{clamp_finite, cx};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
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

/// Busca el máximo de barrera y los dos mínimos de V(φ) = λ(φ² − v²)² − ε·φ (con 0 ≤ ε < ε_spin).
/// Devuelve `None` en régimen espinodal (sin doble pozo ni barrera).
fn double_well_extrema(lambda: f64, v: f64, eps_abs: f64) -> Option<(f64, f64, f64)> {
    // Límite espinodal exacto: V'(±v/√3) = ∓(8 / 3√3) λ v³
    let eps_spin = (8.0 / (3.0 * 3.0f64.sqrt())) * lambda * v * v * v;
    if !(eps_abs.is_finite() && eps_spin.is_finite()) || eps_abs >= 0.999 * eps_spin {
        return None;
    }
    let infl = v / 3.0f64.sqrt();
    let bound = (2.4 * v).max(2.5);
    let dv = |x: f64| 4.0 * lambda * x * (x * x - v * v) - eps_abs;
    let bisect = |mut lo: f64, mut hi: f64| -> f64 {
        let flo = dv(lo);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let fmid = dv(mid);
            if fmid == 0.0 || (hi - lo).abs() <= 1e-14 {
                return mid;
            }
            if (flo <= 0.0 && fmid <= 0.0) || (flo >= 0.0 && fmid >= 0.0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let phi_f = bisect(-bound, -infl);
    let phi_b = bisect(-infl, infl);
    let phi_t = bisect(infl, bound);
    if !(phi_f < phi_b && phi_b < phi_t) {
        return None;
    }
    Some((phi_f, phi_b, phi_t))
}

#[inline]
fn double_well_v(phi: f64, lambda: f64, v: f64, eps: f64) -> f64 {
    let d = phi * phi - v * v;
    lambda * d * d - eps * phi
}

/// Configuración del modelo de pozo doble asimétrico V(φ) = λ(φ² − v²)² − ε·φ bajo decoherencia Lindblad.
#[derive(Clone, Copy)]
pub struct DoubleWellConfig {
    pub lambda: f64,
    pub v: f64,
    pub eps: f64,
    pub hbar: f64,
    pub gamma_dec: f64,
    pub monitor_kind: u32,
    pub t_max: f64,
    pub steps: usize,
}

/// Integrador clásico RK4 en el pozo doble con energía inicial `e_init` (en el falso vacío).
/// Devuelve 1.0 si la trayectoria llega a cruzar la barrera `phi_b`, 0.0 si queda atrapada.
fn classical_double_well_crosses(cfg: &DoubleWellConfig, phi_f: f64, phi_b: f64, e_init: f64, steps: usize) -> f64 {
    let (lambda, v, eps, t_max) = (cfg.lambda, cfg.v, cfg.eps, cfg.t_max);
    let vf = double_well_v(phi_f, lambda, v, eps);
    let p0 = (2.0 * (e_init - vf).max(0.0)).sqrt();
    let mut phi = phi_f;
    let mut p = p0;
    let dt_outer = t_max / steps.max(1) as f64;
    // Subpasos adaptativos para garantizar estabilidad RK4 (ω_max · h ≤ 0,15 << 2,785) incluso en pozos rígidos
    let omega_max = (4.0 * lambda * (1.0 + 6.0 * v * v)).sqrt().max(1.0);
    let n_sub = ((dt_outer * omega_max) / 0.15).ceil().clamp(1.0, 200.0) as usize;
    let dt = dt_outer / n_sub as f64;
    let force = |x: f64| -(4.0 * lambda * x * (x * x - v * v) - eps);
    let mut crossed = false;
    'outer: for _ in 0..steps {
        for _ in 0..n_sub {
            let k1x = p;
            let k1p = force(phi);
            let k2x = p + 0.5 * dt * k1p;
            let k2p = force(phi + 0.5 * dt * k1x);
            let k3x = p + 0.5 * dt * k2p;
            let k3p = force(phi + 0.5 * dt * k2x);
            let k4x = p + dt * k3p;
            let k4p = force(phi + dt * k3x);
            phi += dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0;
            p += dt * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0;
            if !(phi.is_finite() && p.is_finite()) {
                break 'outer;
            }
            if phi > phi_b {
                crossed = true;
            }
        }
    }
    if crossed { 1.0 } else { 0.0 }
}

/// Evolución Lindblad del pozo doble asimétrico en la base truncada de M autoestados de H.
/// `monitor_kind`: 0 = desfase en posición L = √(2γ)·φ; 1 = monitor frío proyectado por debajo de la barrera.
pub fn run_false_vacuum_lockdown(cfg: DoubleWellConfig) -> Vec<f64> {
    let lambda = clamp_finite(cfg.lambda, 0.05, 5.0, 0.5);
    let v = clamp_finite(cfg.v, 0.5, 3.0, 1.0);
    // Simetría exacta φ ↔ −φ: V(φ; −ε) = V(−φ; +ε); fijamos el falso vacío canónicamente en φ < φ_B
    let eps = clamp_finite(cfg.eps, -1.0, 1.0, 0.0).abs();
    let hbar = clamp_finite(cfg.hbar, 0.1, 2.0, 0.5);
    let gamma_dec = clamp_finite(cfg.gamma_dec, 0.0, 50.0, 0.0);
    let monitor_kind = cfg.monitor_kind;
    let t_max = clamp_finite(cfg.t_max, 0.5, 100.0, 10.0);
    let steps = cfg.steps.clamp(50, 8000);
    let norm_cfg = DoubleWellConfig { lambda, v, eps, hbar, gamma_dec, monitor_kind, t_max, steps };

    let n_grid = 64usize;
    let m_trunc = 20usize;
    let l_box = (2.4 * v).max(2.5);
    let dx = 2.0 * l_box / (n_grid + 1) as f64;
    let xs: Vec<f64> = (0..n_grid).map(|i| -l_box + (i + 1) as f64 * dx).collect();
    let Some((phi_f, phi_b, _phi_t)) = double_well_extrema(lambda, v, eps) else {
        // Régimen espinodal (|ε| ≥ ε_spin): no existe barrera ni falso vacío metaestable
        return vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0];
    };
    let v_barrier = double_well_v(phi_b, lambda, v, eps);

    // Hamiltoniano 1D simétrico tridiagonal (diferencias finitas de 2º orden con Dirichlet en ±L):
    // diagonalización directa O(N²) con `diag_sym_tridiag` en vez de Jacobi denso O(N³).
    let kin = hbar * hbar / (2.0 * dx * dx);
    let diag_full: Vec<f64> = xs.iter().map(|&x| 2.0 * kin + double_well_v(x, lambda, v, eps)).collect();
    let sub_full = vec![-kin; n_grid.saturating_sub(1)];
    let (evals, evecs) = diag_sym_tridiag(&diag_full, &sub_full);
    let m = m_trunc.min(n_grid);

    // Estado inicial: estado fundamental del pozo falso aislado (φ <= φ_B)
    let n_left = xs.iter().take_while(|&&x| x <= phi_b).count().clamp(4, n_grid);
    let (_, left_vecs) = diag_sym_tridiag(&diag_full[..n_left], &sub_full[..n_left.saturating_sub(1)]);
    let psi0_grid = &left_vecs[0];

    // Proyección sobre los M primeros autoestados globales
    let mut c0 = vec![0.0f64; m];
    let mut norm2 = 0.0;
    for (c0_a, ev_a) in c0.iter_mut().zip(evecs.iter().take(m)) {
        let s: f64 = ev_a.iter().take(n_left).zip(psi0_grid.iter()).map(|(x, y)| x * y).sum();
        *c0_a = s;
        norm2 += s * s;
    }
    let inv_n = 1.0 / norm2.sqrt().max(1e-30);
    for c in c0.iter_mut() {
        *c *= inv_n;
    }
    let e_init: f64 = (0..m).map(|a| c0[a] * c0[a] * evals[a]).sum();
    let cl_cross = classical_double_well_crosses(&norm_cfg, phi_f, phi_b, e_init, steps.max(400));

    // Operadores en la base truncada M × M: proyector de vacío verdadero P_true y operador de salto L
    // (real simétrico en esta base).
    // monitor_kind = 0: baño de ruido blanco sin corte (L = φ, incluye calentamiento a γ muy alto).
    // monitor_kind = 1: entorno cosmológico frío con corte IR (L = Π_sub·φ·Π_sub proyectado sobre
    //                   los autoestados por debajo de la barrera V_B, sin inyección de energía por
    //                   encima de la barrera: régimen puro de bloqueo de Zenón de Christie et al. 2026).
    let mut p_true = vec![0.0f64; m * m];
    let mut l_sym = vec![0.0f64; m * m];
    for a in 0..m {
        for b in 0..m {
            let mut sp = 0.0;
            let mut sl = 0.0;
            for i in 0..n_grid {
                let prod = evecs[a][i] * evecs[b][i];
                if xs[i] > phi_b {
                    sp += prod;
                }
                sl += prod * xs[i];
            }
            p_true[a * m + b] = sp;
            let keep = monitor_kind != 1 || (evals[a] < v_barrier && evals[b] < v_barrier);
            l_sym[a * m + b] = if keep { sl } else { 0.0 };
        }
    }

    // Diagonalización exacta del operador hermítico L = V diag(ℓ) V^T:
    // en la base propia de L, el disipador D[L](ρ) = rate·(LρL − ½{L², ρ}) tiene propagador
    // analítico exacto CPTP: (V^T e^{dt D} ρ V)_{ab} = exp(−½ rate (ℓ_a − ℓ_b)² dt) (V^T ρ V)_{ab},
    // incondicionalmente estable (sin explosión RK4 ni pérdida de traza/positividad para cualquier γ).
    let (l_evals, l_evecs) = jacobi_symmetric(&l_sym, m);
    let l_spread = if m > 0 && l_evals[0].is_finite() && l_evals[m - 1].is_finite() {
        (l_evals[m - 1] - l_evals[0]).abs()
    } else {
        0.0
    };
    let rate_eff = 2.0 * gamma_dec;
    // Norma espectral exacta del disipador: ‖L_D‖₂ = ½ rate · (ℓ_máx − ℓ_mín)²
    let diss_norm = (0.5 * rate_eff * l_spread * l_spread).max(0.0);

    // Matriz densidad inicial ρ(0) = |ψ₀⟩⟨ψ₀|
    let mut rho = vec![cx(0.0, 0.0); m * m];
    for a in 0..m {
        for b in 0..m {
            rho[a * m + b] = cx(c0[a] * c0[b], 0.0);
        }
    }

    // Paso de Strang exacto: e^{(dt/2) L_H} · e^{dt L_D} · e^{(dt/2) L_H}, dimensionando los pasos
    // con la norma real del disipador y la escala del conmutador (‖L_H‖²‖L_D‖)^(1/3) para resolver
    // la física de Zenón sin saturación artificial; si excede el presupuesto, falla explícitamente con NaN.
    let h_bw = if m > 0 {
        let mut e_lo = f64::INFINITY;
        let mut e_hi = f64::NEG_INFINITY;
        for &ev in evals.iter().take(m) {
            if monitor_kind == 1 && ev >= v_barrier {
                continue;
            }
            if ev < e_lo {
                e_lo = ev;
            }
            if ev > e_hi {
                e_hi = ev;
            }
        }
        if e_lo.is_finite() && e_hi.is_finite() && e_hi > e_lo {
            (e_hi - e_lo) / hbar
        } else {
            0.0
        }
    } else {
        0.0
    };
    let eff_norm = if rate_eff > 0.0 && diss_norm > 0.0 {
        let comm_norm = (h_bw * h_bw * diss_norm).cbrt();
        diss_norm.max(comm_norm)
    } else {
        0.0
    };
    #[cfg(target_arch = "wasm32")]
    const MAX_STRANG_STEPS: usize = 12_000;
    #[cfg(not(target_arch = "wasm32"))]
    const MAX_STRANG_STEPS: usize = 24_000;
    let min_steps = if eff_norm > 0.0 {
        let req = (t_max * (2.0 * eff_norm + 2.0)).ceil();
        if !req.is_finite() || req > MAX_STRANG_STEPS as f64 {
            return vec![
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                e_init,
                v_barrier,
                cl_cross,
                f64::NAN,
                0.0,
            ];
        }
        (req as usize).max(steps).max(100)
    } else {
        steps.max(100)
    };
    let dt = t_max / min_steps as f64;
    let half_phase: Vec<C> = (0..(m * m))
        .map(|k| {
            let a = k / m;
            let b = k % m;
            C::from_polar(1.0, -(evals[a] - evals[b]) * 0.5 * dt / hbar)
        })
        .collect();

    let mut v_mat = vec![cx(0.0, 0.0); m * m];
    let mut vt_mat = vec![cx(0.0, 0.0); m * m];
    let mut damp = vec![1.0f64; m * m];
    if rate_eff > 0.0 {
        for (col, ev) in l_evecs.iter().enumerate().take(m) {
            for (row, &val) in ev.iter().enumerate().take(m) {
                v_mat[row * m + col] = cx(val, 0.0);
                vt_mat[col * m + row] = cx(val, 0.0);
            }
        }
        for a in 0..m {
            for b in 0..m {
                let diff = l_evals[a] - l_evals[b];
                damp[a * m + b] = (-0.5 * rate_eff * diff * diff * dt).exp();
            }
        }
    }

    let mut sc = LindbladScratch::new(m);

    let measure = |r: &[C]| -> (f64, f64, f64) {
        let mut pt = 0.0;
        let mut tr = 0.0;
        let mut pur = 0.0;
        for a in 0..m {
            tr += r[a * m + a].re;
            for b in 0..m {
                pt += p_true[a * m + b] * r[b * m + a].re;
                pur += r[a * m + b].norm_sqr();
            }
        }
        (pt.clamp(0.0, 1.0), pur, (tr - 1.0).abs())
    };

    let sample_n = 80usize.min(min_steps);
    let sample_every = (min_steps / sample_n).max(1);
    let mut series = Vec::with_capacity(3 * (sample_n + 2));
    let (pt0, pur0, _) = measure(&rho);
    series.extend_from_slice(&[0.0, pt0, pur0]);
    let mut pt_max = pt0;
    let mut pt_int = 0.0;
    let mut max_tr_err = 0.0f64;

    let mut prev_rho = rho.clone();
    let mut failed_nan = false;
    let mut t_elapsed = 0.0f64;
    for step in 1..=min_steps {
        prev_rho.copy_from_slice(&rho);
        for (r, &hp) in rho.iter_mut().zip(&half_phase) {
            *r *= hp;
        }
        if rate_eff > 0.0 {
            mat_mul_into(&vt_mat, &rho, m, &mut sc.t1);
            mat_mul_into(&sc.t1, &v_mat, m, &mut sc.t2);
            for (z, &d) in sc.t2.iter_mut().zip(&damp) {
                *z *= d;
            }
            mat_mul_into(&v_mat, &sc.t2, m, &mut sc.t1);
            mat_mul_into(&sc.t1, &vt_mat, m, &mut rho);
        }
        for (r, &hp) in rho.iter_mut().zip(&half_phase) {
            *r *= hp;
        }
        // Simetrización hermítica para eliminar deriva numérica de redondeo
        for a in 0..m {
            rho[a * m + a].im = 0.0;
            for b in (a + 1)..m {
                let avg = (rho[a * m + b] + rho[b * m + a].conj()) * 0.5;
                rho[a * m + b] = avg;
                rho[b * m + a] = avg.conj();
            }
        }
        if !rho.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            rho.copy_from_slice(&prev_rho);
            failed_nan = true;
            break;
        }
        let (pt, pur, terr) = measure(&rho);
        pt_max = crate::util::max_propagating_nan(pt_max, pt);
        pt_int += pt * dt;
        t_elapsed = step as f64 * dt;
        max_tr_err = crate::util::max_propagating_nan(max_tr_err, terr);
        if step.is_multiple_of(sample_every) || step == min_steps {
            series.extend_from_slice(&[t_elapsed, pt, pur]);
        }
    }

    let (pt_final, pur_final, p_mean, e_final) = if failed_nan {
        max_tr_err = f64::NAN;
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    } else {
        let (pf, purf, _) = measure(&rho);
        let ef: f64 = (0..m).map(|a| rho[a * m + a].re * evals[a]).sum();
        let pm = if t_elapsed > 0.0 { pt_int / t_elapsed } else { pf };
        (pf, purf, pm, ef)
    };
    let n_pts = (series.len() / 3) as f64;
    // Cabecera de 10 valores:
    // [0] p_true_final, [1] p_true_max, [2] p_true_mean, [3] purity_final,
    // [4] max_trace_err, [5] e_init, [6] v_barrier, [7] classical_crosses,
    // [8] e_final, [9] n_pts, seguido de n_pts ternas (t, p_true, purity).
    let mut out = vec![pt_final, pt_max, p_mean, pur_final, max_tr_err, e_init, v_barrier, cl_cross, e_final, n_pts];
    out.extend_from_slice(&series);
    out
}

/// Entropía exacta de von Neumann S_vN(ρ) = −Tr(ρ ln ρ) en nats de una matriz densidad
/// Calcula `(S_vN(ρ), λ_min(ρ))` de una matriz densidad hermítica `n × n` (fila mayor).
/// Si algún autovalor no es finito devuelve `(NaN, NaN)`; si `λ_min < -1e-4` (violación de
/// positividad física) devuelve `(NaN, λ_min)` en lugar de descartar silenciosamente autovalores negativos.
fn hermitian_spectrum_stats(rho: &[C], n: usize) -> (f64, f64) {
    let Some(n2) = n.checked_mul(n) else {
        return (f64::NAN, f64::NAN);
    };
    if n == 0 || rho.len() < n2 {
        return (f64::NAN, f64::NAN);
    }
    let mut sym = vec![cx(0.0, 0.0); n2];
    for i in 0..n {
        let diag = rho[i * n + i].re;
        if !diag.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        sym[i * n + i] = cx(diag, 0.0);
        for j in (i + 1)..n {
            let avg = (rho[i * n + j] + rho[j * n + i].conj()) * 0.5;
            if !(avg.re.is_finite() && avg.im.is_finite()) {
                return (f64::NAN, f64::NAN);
            }
            sym[i * n + j] = avg;
            sym[j * n + i] = avg.conj();
        }
    }
    let evals = hermitian_eigvals(sym, n);
    if evals.len() != n || !evals.iter().all(|v| v.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let mut min_eig = f64::INFINITY;
    let mut s = 0.0f64;
    for &lam in &evals {
        if lam < min_eig {
            min_eig = lam;
        }
        if lam > 1e-15 {
            s -= lam * lam.ln();
        }
    }
    if min_eig < -1e-4 {
        return (f64::NAN, min_eig);
    }
    (s.max(0.0), min_eig)
}

/// Entropía de von Neumann exacta `S_vN(ρ) = −Tr(ρ ln ρ)` (en nats) de una matriz densidad
/// hermítica `n × n` (fila mayor), diagonalizada con `hermitian_eigvals`.
/// Señala `NaN` explícito si `ρ` pierde positividad (`λ_min < -1e-4`).
pub(crate) fn von_neumann_entropy_hermitian(rho: &[C], n: usize) -> f64 {
    hermitian_spectrum_stats(rho, n).0
}

/// Evalúa la función de Wigner exacta W(q, p) de una matriz densidad ρ en base de Fock (n × n)
/// mediante la recurrencia escalada sin desbordamiento de polinomios de Laguerre asociados,
/// precalculando raíces/factores y explotando la simetría radial D₄ (8×) para cualquier ρ compleja.
/// Devuelve `(grid, w_neg, w_min, int_w, s_wig_pos)` donde `s_wig_pos = −∬_{W>0} W ln(2π W) dq dp`
/// coincide con la entropía diferencial clásica de espacio de fases (en celdas de Planck 2πħ)
/// cuando W(q, p) ≥ 0.
pub(crate) fn eval_wigner_grid(rho: &[C], n_fock: usize, grid_n: usize, lim: f64) -> (Vec<f64>, f64, f64, f64, f64) {
    let grid_n = grid_n.max(2);
    if n_fock == 0 || rho.len() < n_fock.saturating_mul(n_fock) {
        return (vec![0.0f64; grid_n.saturating_mul(grid_n)], 0.0, 0.0, 0.0, 0.0);
    }
    if !lim.is_finite() || lim <= 0.0 {
        return (vec![f64::NAN; grid_n.saturating_mul(grid_n)], f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let dq = 2.0 * lim / (grid_n - 1) as f64;
    let mut log_fact = vec![0.0f64; n_fock + 1];
    let mut sqrt_tab = vec![0.0f64; n_fock + 1];
    let mut inv_sqrt = vec![0.0f64; n_fock + 1];
    for k in 1..=n_fock {
        let kf = k as f64;
        log_fact[k] = log_fact[k - 1] + kf.ln();
        sqrt_tab[k] = kf.sqrt();
        inv_sqrt[k] = 1.0 / sqrt_tab[k];
    }
    let mut grid = vec![0.0f64; grid_n * grid_n];
    let mut cos_k = vec![0.0f64; n_fock];
    let mut sin_k = vec![0.0f64; n_fock];
    let mut a_rad = vec![0.0f64; n_fock];
    let mut b_rad = vec![0.0f64; n_fock];
    let inv_pi = 1.0 / PI;
    let half = grid_n.div_ceil(2);

    // Recorre solo el octante fundamental 0 ≤ iy ≤ ix < ceil(grid_n/2): los hasta 8 puntos de la
    // órbita D₄ comparten exactamente el mismo radio r² = q² + p², así que las sumas radiales O(n_fock²)
    // (a_rad[k], b_rad[k]) se evalúan una única vez y las 8 fases angulares se reconstruyen en O(n_fock).
    for iy in 0..half {
        let p = -lim + iy as f64 * dq;
        let my = grid_n - 1 - iy;
        for ix in iy..half {
            let q = -lim + ix as f64 * dq;
            let mx = grid_n - 1 - ix;
            let r2 = q * q + p * p;
            let x = 2.0 * r2;
            let u = x.sqrt();
            let ex = (-0.5 * x).exp();
            let use_mul_rec = ex > 1e-250;
            let ln_u = if !use_mul_rec && u >= 1e-30 { u.ln() } else { 0.0 };

            let mut f0_rec = ex;
            for k in 0..n_fock {
                let f0 = if k == 0 {
                    ex
                } else if u < 1e-30 {
                    0.0
                } else if use_mul_rec {
                    f0_rec *= u * inv_sqrt[k];
                    f0_rec
                } else {
                    (-0.5 * x + (k as f64) * ln_u - 0.5 * log_fact[k]).exp()
                };
                let mut f_prev2 = 0.0;
                let mut f_prev1 = f0;
                let mut ak = 0.0;
                let mut bk = 0.0;
                let mut sign = 1.0;
                let kf = k as f64;
                for m in 0..(n_fock - k) {
                    let fm = if m == 0 {
                        f0
                    } else if m == 1 {
                        (1.0 + kf - x) * inv_sqrt[1 + k] * f0
                    } else {
                        let mf = m as f64;
                        let inv_d = inv_sqrt[m] * inv_sqrt[m + k];
                        let prev2_c = sqrt_tab[m - 1] * sqrt_tab[m - 1 + k];
                        ((2.0 * mf - 1.0 + kf - x) * f_prev1 - prev2_c * f_prev2) * inv_d
                    };
                    if m >= 1 {
                        f_prev2 = f_prev1;
                        f_prev1 = fm;
                    }
                    let r_mn = rho[m * n_fock + (m + k)];
                    let sfm = sign * fm;
                    ak += sfm * r_mn.re;
                    bk += sfm * r_mn.im;
                    sign = -sign;
                }
                a_rad[k] = ak;
                b_rad[k] = bk;
            }

            let (ct, st) = if r2 > 1e-30 {
                let r = r2.sqrt();
                (q / r, p / r)
            } else {
                (1.0, 0.0)
            };
            cos_k[0] = 1.0;
            sin_k[0] = 0.0;
            for k in 1..n_fock {
                cos_k[k] = cos_k[k - 1] * ct - sin_k[k - 1] * st;
                sin_k[k] = sin_k[k - 1] * ct + cos_k[k - 1] * st;
            }

            // Reconstrucción exacta de los 8 puntos de la órbita D₄:
            //   w0:(q,p)  w1:(q,-p)  w2:(-q,p)  w3:(-q,-p)
            //   w4:(p,q)  w5:(-p,q)  w6:(p,-q)  w7:(-p,-q)
            let mut w = [a_rad[0]; 8];
            for k in 1..n_fock {
                let ak = 2.0 * a_rad[k];
                let bk = 2.0 * b_rad[k];
                let c = cos_k[k];
                let s = sin_k[k];
                let t_plus = ak * c - bk * s;
                let t_minus = ak * c + bk * s;
                w[0] += t_plus;
                w[1] += t_minus;
                if (k & 1) == 0 {
                    w[2] += t_minus;
                    w[3] += t_plus;
                } else {
                    w[2] -= t_minus;
                    w[3] -= t_plus;
                }
                match k & 3 {
                    0 => {
                        w[4] += t_minus;
                        w[5] += t_plus;
                        w[6] += t_plus;
                        w[7] += t_minus;
                    }
                    1 => {
                        let u_plus = ak * s - bk * c;
                        let u_minus = ak * s + bk * c;
                        w[4] += u_plus;
                        w[5] -= u_minus;
                        w[6] += u_minus;
                        w[7] -= u_plus;
                    }
                    2 => {
                        w[4] -= t_minus;
                        w[5] -= t_plus;
                        w[6] -= t_plus;
                        w[7] -= t_minus;
                    }
                    _ => {
                        let u_plus = ak * s - bk * c;
                        let u_minus = ak * s + bk * c;
                        w[4] -= u_plus;
                        w[5] += u_minus;
                        w[6] -= u_minus;
                        w[7] += u_plus;
                    }
                }
            }
            for v in &mut w {
                *v *= inv_pi;
            }
            grid[iy * grid_n + ix] = w[0];
            grid[my * grid_n + ix] = w[1];
            grid[iy * grid_n + mx] = w[2];
            grid[my * grid_n + mx] = w[3];
            grid[ix * grid_n + iy] = w[4];
            grid[ix * grid_n + my] = w[5];
            grid[mx * grid_n + iy] = w[6];
            grid[mx * grid_n + my] = w[7];
        }
    }

    let mut w_min = f64::INFINITY;
    let mut int_w = 0.0;
    let mut int_abs = 0.0;
    let mut s_wig_pos = 0.0;
    let two_pi = 2.0 * PI;
    let dq2 = dq * dq;
    for iy in 0..grid_n {
        let wy = if iy == 0 || iy + 1 == grid_n { 0.5 } else { 1.0 } * dq2;
        let row = iy * grid_n;
        for ix in 0..grid_n {
            let w_val = grid[row + ix];
            if w_val.is_nan() || w_val < w_min {
                w_min = w_val;
            }
            let wx = if ix == 0 || ix + 1 == grid_n { 0.5 } else { 1.0 };
            let wt = wx * wy;
            int_w += wt * w_val;
            int_abs += wt * w_val.abs();
            if w_val > 1e-15 {
                s_wig_pos -= wt * w_val * (two_pi * w_val).ln();
            }
        }
    }
    // Negatividad de Kenfack–Życzkowski invariante al recorte de colas en la caja finita:
    // ∫(|W| − W) = −2 ∫_{W<0} W (coincide con ∫|W| − 1 cuando ∫W = 1).
    let neg = (int_abs - int_w).max(0.0);
    (grid, neg, w_min, int_w, s_wig_pos)
}

/// Configuración del oscilador cuántico abierto en base de Fock (función de Wigner).
#[derive(Clone, Copy)]
pub struct WignerOscConfig {
    pub omega: f64,
    pub xi: f64,
    pub g3: f64,
    pub g4: f64,
    pub gamma_phi: f64,
    pub gamma_th: f64,
    pub n_th: f64,
    pub init_kind: u32,
    pub alpha0: f64,
    pub t_max: f64,
    pub steps: usize,
    pub grid_n: usize,
    pub lim: f64,
}

/// Operadores canónicos del oscilador armónico en base de Fock truncada a `nf` niveles.
struct FockBasisOps {
    a_op: Vec<C>,
    adag_op: Vec<C>,
    q_op: Vec<C>,
    p_op: Vec<C>,
    q2: Vec<C>,
    p2: Vec<C>,
    n_op: Vec<C>,
    a_adag: Vec<C>,
}

impl FockBasisOps {
    fn new(nf: usize) -> Self {
        let nf2 = nf * nf;
        let inv_s2 = 1.0 / 2.0f64.sqrt();
        let mut a_op = vec![cx(0.0, 0.0); nf2];
        for n in 0..(nf - 1) {
            a_op[n * nf + (n + 1)] = cx(((n + 1) as f64).sqrt(), 0.0);
        }
        let adag_op = mat_dag(&a_op, nf);
        let mut q_op = vec![cx(0.0, 0.0); nf2];
        let mut p_op = vec![cx(0.0, 0.0); nf2];
        for (((q, p), &a), &ad) in q_op.iter_mut().zip(&mut p_op).zip(&a_op).zip(&adag_op) {
            *q = (a + ad) * inv_s2;
            *p = cx(0.0, inv_s2) * (ad - a);
        }
        let q2 = mat_mul(&q_op, &q_op, nf);
        let p2 = mat_mul(&p_op, &p_op, nf);
        let n_op = mat_mul(&adag_op, &a_op, nf);
        let a_adag = mat_mul(&a_op, &adag_op, nf);
        Self { a_op, adag_op, q_op, p_op, q2, p2, n_op, a_adag }
    }
}

/// Construye un estado puro normalizado en base de Fock (`init_kind`: 0 = vacío, 1 = coherente `|α₀⟩`,
/// 2 = gato par `(|α₀⟩ + |−α₀⟩)/√N`) y su matriz densidad `ρ = |ψ₀⟩⟨ψ₀|`.
fn build_fock_pure_density(nf: usize, init_kind: u32, alpha0: f64) -> (Vec<C>, Vec<C>) {
    let mut psi0 = vec![cx(0.0, 0.0); nf];
    match init_kind {
        1 => {
            let mut coef = (-0.5 * alpha0 * alpha0).exp();
            psi0[0] = cx(coef, 0.0);
            for (n, slot) in psi0.iter_mut().enumerate().skip(1) {
                coef *= alpha0 / (n as f64).sqrt();
                *slot = cx(coef, 0.0);
            }
        }
        2 => {
            let mut coef = (-0.5 * alpha0 * alpha0).exp();
            psi0[0] = cx(2.0 * coef, 0.0);
            for (n, slot) in psi0.iter_mut().enumerate().skip(1) {
                coef *= alpha0 / (n as f64).sqrt();
                if n.is_multiple_of(2) {
                    *slot = cx(2.0 * coef, 0.0);
                }
            }
        }
        _ => {
            psi0[0] = cx(1.0, 0.0);
        }
    }
    let nrm: f64 = psi0.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt().max(1e-30);
    for z in psi0.iter_mut() {
        *z /= nrm;
    }
    let mut rho = vec![cx(0.0, 0.0); nf * nf];
    for i in 0..nf {
        for j in 0..nf {
            rho[i * nf + j] = psi0[i] * psi0[j].conj();
        }
    }
    (psi0, rho)
}

/// Ejecuta un intento de subpaso CPTP de 2.º orden y verifica finitud, traza, pureza y diagonal ≥ −1e-6.
#[allow(clippy::too_many_arguments)]
fn cptp_try_step(
    stepper: &mut CptpLindbladStepper,
    rho: &[C],
    cand: &mut [C],
    step_h: f64,
    h_op: Option<&[C]>,
    jumps: &[LindbladJump<'_>],
    nf: usize,
    sc: &mut LindbladScratch,
) -> bool {
    if !stepper.prepare(step_h, h_op, jumps, sc) {
        return false;
    }
    stepper.step(rho, cand, step_h, jumps, sc);
    if !cand.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return false;
    }
    let mut tr_c = 0.0;
    let mut min_diag = f64::INFINITY;
    for i in 0..nf {
        let d = cand[i * nf + i].re;
        tr_c += d;
        min_diag = min_diag.min(d);
    }
    let pur_c: f64 = cand.iter().map(|z| z.norm_sqr()).sum();
    (tr_c - 1.0).abs() <= 1e-4 && pur_c <= 1.0 + 1e-4 && min_diag >= -1e-6
}

/// Valor esperado real `Re Tr(op · rho)` de un operador `nf × nf`.
#[inline]
fn expect_real_op(op: &[C], rho: &[C], nf: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..nf {
        for j in 0..nf {
            s += (op[i * nf + j] * rho[j * nf + i]).re;
        }
    }
    s
}

/// Evolución Lindblad en base de Fock (N_F = 24) con compresión ξ, no linealidad g₃ q³ + g₄ q⁴,
/// desfase γ_φ D[q] y baño térmico γ_th [(n_th+1) D[a] + n_th D[a†]].
/// `init_kind`: 0 = vacío |0⟩, 1 = coherente |α₀⟩, 2 = gato de Schrödinger (|α₀⟩ + |−α₀⟩)/√N.
pub fn run_wigner_open_oscillator(cfg: WignerOscConfig) -> (Vec<f64>, Vec<f64>) {
    let omega = clamp_finite(cfg.omega, 0.0, 20.0, 1.0);
    let xi = clamp_finite(cfg.xi, -5.0, 5.0, 0.0);
    let g3 = clamp_finite(cfg.g3, -2.0, 2.0, 0.0);
    let g4 = clamp_finite(cfg.g4, -2.0, 2.0, 0.0);
    let gamma_phi = clamp_finite(cfg.gamma_phi, 0.0, 20.0, 0.0);
    let gamma_th = clamp_finite(cfg.gamma_th, 0.0, 20.0, 0.0);
    let n_th = clamp_finite(cfg.n_th, 0.0, 10.0, 0.0);
    let init_kind = cfg.init_kind;
    let alpha0 = clamp_finite(cfg.alpha0, -4.0, 4.0, 0.0);
    let t_max = clamp_finite(cfg.t_max, 0.0, 40.0, 1.0);
    let steps = cfg.steps.clamp(1, 4000);
    let grid_n = cfg.grid_n.clamp(16, 96);
    let lim = clamp_finite(cfg.lim, 2.0, 8.0, 4.0);

    #[cfg(target_arch = "wasm32")]
    let nf: usize = if n_th > 3.0 || alpha0.abs() > 2.5 { 32 } else { 24 };
    #[cfg(not(target_arch = "wasm32"))]
    let nf: usize = if n_th > 3.0 || alpha0.abs() > 2.5 { 40 } else { 24 };
    let nf2 = nf * nf;
    let fock = FockBasisOps::new(nf);
    let q3 = mat_mul(&fock.q2, &fock.q_op, nf);
    let q4 = mat_mul(&fock.q2, &fock.q2, nf);
    let a2 = mat_mul(&fock.a_op, &fock.a_op, nf);
    let adag2 = mat_mul(&fock.adag_op, &fock.adag_op, nf);

    // Hamiltoniano hermítico H = ω a†a + (iξ/2)(a†² − a²) + g₃ q³ + g₄ q⁴
    let mut h_op = vec![cx(0.0, 0.0); nf2];
    for n in 0..nf {
        h_op[n * nf + n] += cx(omega * n as f64, 0.0);
    }
    for ((((h, &ad2), &a2_v), &q3_v), &q4_v) in h_op.iter_mut().zip(&adag2).zip(&a2).zip(&q3).zip(&q4) {
        *h += cx(0.0, 0.5 * xi) * (ad2 - a2_v) + q3_v * g3 + q4_v * g4;
    }

    // Estado inicial |ψ₀⟩ y matriz densidad ρ₀ = |ψ₀⟩⟨ψ₀| en base de Fock
    let (psi0, mut rho) = build_fock_pure_density(nf, init_kind, alpha0);

    // Cota superior rigurosa de la norma del Liouvilliano completo:
    //   ‖L‖ ≤ 2‖H‖_∞ + 2 γ_φ ‖q²‖_∞ + 2 γ_th (n_th + 1) ‖a†a‖_∞ + 2 γ_th n_th ‖aa†‖_∞
    // incluyendo todos los términos anarmónicos g₃ q³ + g₄ q⁴ y todos los disipadores.
    let h_norm = hermitian_op_norm_bound(&h_op, nf);
    let d_phi_norm = 2.0 * gamma_phi * hermitian_op_norm_bound(&fock.q2, nf);
    let d_down_norm = 2.0 * gamma_th * (n_th + 1.0) * hermitian_op_norm_bound(&fock.n_op, nf);
    let d_up_norm = 2.0 * gamma_th * n_th * hermitian_op_norm_bound(&fock.a_adag, nf);
    let d_norm = d_phi_norm + d_down_norm + d_up_norm;

    let mut evolved_exact = false;
    if t_max > 0.0 && gamma_phi == 0.0 && gamma_th == 0.0 {
        // Evolución unitaria pura exacta: |ψ(t)⟩ = exp(−i H t_max) |ψ₀⟩, incondicionalmente estable
        // incluso para términos cuárticos rígidos g₄ q⁴.
        let minus_i_h_t: Vec<C> = h_op.iter().map(|&z| cx(0.0, -t_max) * z).collect();
        let u_mat = expm_c64(&minus_i_h_t, nf);
        if u_mat.len() == nf2 && u_mat.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            let mut psi_t = vec![cx(0.0, 0.0); nf];
            for (i, slot) in psi_t.iter_mut().enumerate() {
                let mut acc = cx(0.0, 0.0);
                for (j, &p0) in psi0.iter().enumerate() {
                    acc += u_mat[i * nf + j] * p0;
                }
                *slot = acc;
            }
            let norm2_t: f64 = psi_t.iter().map(|z| z.norm_sqr()).sum();
            if norm2_t.is_finite() && (norm2_t - 1.0).abs() < 1e-6 {
                for i in 0..nf {
                    for j in 0..nf {
                        rho[i * nf + j] = psi_t[i] * psi_t[j].conj();
                    }
                }
                evolved_exact = true;
            }
        }
    }

    if t_max > 0.0 && !evolved_exact {
        let n_outer = steps.max(1);
        let dt_outer = t_max / n_outer as f64;
        // En el integrador CPTP de 2.º orden, K₀ = exp(−i h H/2 − h Γ/4) integra exactamente la parte
        // unitaria y el decaimiento Γ = ½ Σ γ_k L_k†L_k; el paso se controla por la norma de saltos
        // `gamma_norm = ½ d_norm` y el término de conmutador `O(h³ ‖H‖² ‖Γ‖)` → `(‖H‖² ‖Γ‖)^{1/3}`.
        let gamma_norm = 0.5 * d_norm;
        let comm_norm = if h_norm > 0.0 && gamma_norm > 0.0 {
            (h_norm * h_norm * gamma_norm).cbrt()
        } else {
            0.0
        };
        let eff_norm = gamma_norm.max(comm_norm);
        let n_sub_init = if eff_norm > 0.0 && eff_norm.is_finite() {
            ((dt_outer * eff_norm) / 0.8).ceil().max(1.0) as usize
        } else {
            1usize
        };
        #[cfg(target_arch = "wasm32")]
        const MAX_TOTAL_SUBSTEPS: usize = 120_000;
        #[cfg(not(target_arch = "wasm32"))]
        const MAX_TOTAL_SUBSTEPS: usize = 500_000;

        // Fallo rápido antes de asignar ni ejecutar trabajo si la estimación mínima ya excede el presupuesto
        if n_outer.saturating_mul(n_sub_init) > MAX_TOTAL_SUBSTEPS {
            return (vec![f64::NAN; 11], vec![f64::NAN; grid_n * grid_n]);
        }

        let jumps = [
            LindbladJump { kind: JumpKind::PositionQ, ldag_l: &fock.q2, rate: gamma_phi },
            LindbladJump { kind: JumpKind::Annihilate, ldag_l: &fock.n_op, rate: gamma_th * (n_th + 1.0) },
            LindbladJump { kind: JumpKind::Create, ldag_l: &fock.a_adag, rate: gamma_th * n_th },
        ];
        let mut sc = LindbladScratch::new(nf);
        let mut stepper = CptpLindbladStepper::new(nf);
        let mut k1 = vec![cx(0.0, 0.0); nf2];
        let mut cand = vec![cx(0.0, 0.0); nf2];
        let mut total_substeps = 0usize;
        let mut h = dt_outer / n_sub_init as f64;
        let mut truncated = false;

        let rhs_full = |r: &[C], dr: &mut [C], sc_r: &mut LindbladScratch| {
            // H y ρ son hermíticas: [H, ρ]_{ij} = (H ρ)_{ij} − (H ρ)_{ji}^* (un único producto)
            mat_mul_into(&h_op, r, nf, &mut sc_r.t1);
            for i in 0..nf {
                for j in 0..nf {
                    let comm = sc_r.t1[i * nf + j] - sc_r.t1[j * nf + i].conj();
                    dr[i * nf + j] = cx(comm.im, -comm.re);
                }
            }
            for &jp in &jumps {
                add_lindblad_term(r, jp, nf, dr, sc_r);
            }
        };

        // Bucle continuo directo sobre [0, t_max]: al no registrar serie temporal intermedia, evita
        // recortes residuales repetidos por paso externo y mantiene el caché de `stepper` caliente.
        let mut t_cur = 0.0f64;
        let mut halvings = 0usize;
        while t_cur + 1e-14 * t_max < t_max {
            if total_substeps >= MAX_TOTAL_SUBSTEPS {
                truncated = true;
                break;
            }
            let step_h = h.min(t_max - t_cur);
            // Detección periódica de estado estacionario (evita miles de pasos superfluos una vez relajado)
            if total_substeps.is_multiple_of(32) {
                rhs_full(&rho, &mut k1, &mut sc);
                let k1_norm = k1.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                let t_rem = (t_max - t_cur).max(0.0);
                if k1_norm.is_finite() && k1_norm * (nf as f64).sqrt() * t_rem < 1e-13 {
                    break;
                }
            }

            let step_ok = cptp_try_step(
                &mut stepper,
                &rho,
                &mut cand,
                step_h,
                Some(&h_op),
                &jumps,
                nf,
                &mut sc,
            );
            if step_ok {
                rho.copy_from_slice(&cand);
                t_cur += step_h;
                halvings = 0;
                total_substeps += 1;
            } else {
                halvings += 1;
                if halvings > 12 {
                    truncated = true;
                    break;
                }
                h = 0.5 * step_h;
            }
        }
        if truncated {
            return (vec![f64::NAN; 11], vec![f64::NAN; grid_n * grid_n]);
        }
    }

    // Observables finales (verificación espectral explícita de positividad λ_min ≥ −1e-4)
    let (s_vn, min_eig) = hermitian_spectrum_stats(&rho, nf);
    if !s_vn.is_finite() || !min_eig.is_finite() || min_eig < -1e-4 {
        return (vec![f64::NAN; 11], vec![f64::NAN; grid_n * grid_n]);
    }
    let tr: f64 = (0..nf).map(|i| rho[i * nf + i].re).sum();
    let purity: f64 = rho.iter().map(|z| z.norm_sqr()).sum();
    let mean_q = expect_real_op(&fock.q_op, &rho, nf);
    let mean_p = expect_real_op(&fock.p_op, &rho, nf);
    let var_q = (expect_real_op(&fock.q2, &rho, nf) - mean_q * mean_q).max(0.0);
    let var_p = (expect_real_op(&fock.p2, &rho, nf) - mean_p * mean_p).max(0.0);
    let edge_prob = rho[(nf - 1) * nf + (nf - 1)].re.max(0.0);
    let mean_n = expect_real_op(&fock.n_op, &rho, nf);
    let (grid, w_neg, w_min, w_norm, s_wig_pos) = eval_wigner_grid(&rho, nf, grid_n, lim);
    // [0] w_neg, [1] w_min, [2] purity, [3] var_q, [4] var_p, [5] w_norm,
    // [6] trace_err, [7] edge_prob, [8] mean_n, [9] s_vn, [10] s_wig_pos
    let summary = vec![w_neg, w_min, purity, var_q, var_p, w_norm, (tr - 1.0).abs(), edge_prob, mean_n, s_vn, s_wig_pos];
    (summary, grid)
}

/// Diagnóstico 1 de Reverse Physics (Carcassi, Landini y Aidala, Physica Scripta / arXiv:2411.00972):
/// evalúa el límite clásico de alta entropía en 1 modo evolucionando un gato de Schrödinger
/// (|α₀⟩ + |−α₀⟩)/√N en base de Fock (N_F = 28) acoplado a un baño térmico de Lindblad
/// (γ_th, n_th) a lo largo de t ∈ {0, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0}.
/// Compara además contra el vacío puro |0⟩ (donde S_vN = 0 pero S_Wig − S_vN = 1 − ln 2 ≈ 0,3069).
///
/// Devuelve cabecera de 9 valores:
/// `[vac_ent_gap, init_neg, final_neg, init_svn, final_svn, final_ent_gap, final_dqdp, max_trace_err, n_pts]`
/// seguida de `n_pts` bloques de 9 valores:
/// `[t, s_vn, s_wig_pos, ent_gap, w_neg, purity, dq_dp, mean_n, edge_prob]`.
pub fn run_reverse_physics_high_entropy_limit(alpha0: f64, gamma_th: f64, n_th: f64) -> Vec<f64> {
    let alpha0 = clamp_finite(alpha0, 0.5, 2.4, 1.6);
    let gamma_th = clamp_finite(gamma_th, 0.05, 5.0, 0.5);
    let n_th = clamp_finite(n_th, 0.2, 4.0, 2.0);

    let nf = 28usize;
    let nf2 = nf * nf;
    let grid_n = 60usize;
    let lim = 6.2f64;

    let fock = FockBasisOps::new(nf);

    // Control de vacío puro |0⟩: S_vN = 0, S_Wig = 1 − ln 2 ≈ 0,3069
    let mut rho_vac = vec![cx(0.0, 0.0); nf2];
    rho_vac[0] = cx(1.0, 0.0);
    let (_, _, _, _, s_wig_vac) = eval_wigner_grid(&rho_vac, nf, grid_n, lim);
    let s_vn_vac = von_neumann_entropy_hermitian(&rho_vac, nf);
    let vac_ent_gap = (s_wig_vac - s_vn_vac).abs();

    // Estado inicial: gato par (|α₀⟩ + |−α₀⟩)/√N
    let (_psi0, mut rho) = build_fock_pure_density(nf, 2, alpha0);

    let times = [0.0f64, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0];
    let gamma_norm = gamma_th * (n_th + 1.0) * hermitian_op_norm_bound(&fock.n_op, nf)
        + gamma_th * n_th * hermitian_op_norm_bound(&fock.a_adag, nf);
    let dt_base = if gamma_norm > 0.0 && gamma_norm.is_finite() {
        (0.4 / gamma_norm).min(0.025)
    } else {
        0.01
    };

    let jumps = [
        LindbladJump { kind: JumpKind::Annihilate, ldag_l: &fock.n_op, rate: gamma_th * (n_th + 1.0) },
        LindbladJump { kind: JumpKind::Create, ldag_l: &fock.a_adag, rate: gamma_th * n_th },
    ];
    let mut sc = LindbladScratch::new(nf);
    let mut stepper = CptpLindbladStepper::new(nf);
    let mut cand = vec![cx(0.0, 0.0); nf2];

    let mut records: Vec<[f64; 9]> = Vec::with_capacity(times.len());
    let mut max_trace_err = 0.0f64;
    let mut t_cur = 0.0f64;
    let mut failed = false;

    for &t_target in &times {
        let dt_seg = (t_target - t_cur).max(0.0);
        if dt_seg > 0.0 && !failed {
            let n_sub_init = ((dt_seg / dt_base).ceil() as usize).clamp(1, 20_000);
            let mut h = dt_seg / n_sub_init as f64;
            let mut t_in = 0.0f64;
            let mut halvings = 0usize;
            let mut sub_count = 0usize;
            while t_in + 1e-14 * dt_seg < dt_seg {
                if sub_count >= 40_000 {
                    failed = true;
                    break;
                }
                let step_h = h.min(dt_seg - t_in);
                let step_ok = cptp_try_step(
                    &mut stepper,
                    &rho,
                    &mut cand,
                    step_h,
                    None,
                    &jumps,
                    nf,
                    &mut sc,
                );
                if step_ok {
                    rho.copy_from_slice(&cand);
                    t_in += step_h;
                    halvings = 0;
                    sub_count += 1;
                } else {
                    halvings += 1;
                    if halvings > 12 {
                        failed = true;
                        break;
                    }
                    h = 0.5 * step_h;
                }
            }
            t_cur = t_target;
        }
        if failed {
            records.push([t_cur, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN]);
            max_trace_err = f64::NAN;
            continue;
        }

        let tr: f64 = (0..nf).map(|i| rho[i * nf + i].re).sum();
        max_trace_err = crate::util::max_propagating_nan(max_trace_err, (tr - 1.0).abs());
        let purity: f64 = rho.iter().map(|z| z.norm_sqr()).sum();
        let mean_q = expect_real_op(&fock.q_op, &rho, nf);
        let mean_p = expect_real_op(&fock.p_op, &rho, nf);
        let var_q = (expect_real_op(&fock.q2, &rho, nf) - mean_q * mean_q).max(0.0);
        let var_p = (expect_real_op(&fock.p2, &rho, nf) - mean_p * mean_p).max(0.0);
        let dq_dp = (var_q * var_p).sqrt();
        let mean_n = expect_real_op(&fock.n_op, &rho, nf);
        let edge_prob = rho[(nf - 1) * nf + (nf - 1)].re.max(0.0);
        let (s_vn, min_eig) = hermitian_spectrum_stats(&rho, nf);
        if !s_vn.is_finite() || !min_eig.is_finite() || min_eig < -1e-4 {
            failed = true;
            records.push([t_cur, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN]);
            max_trace_err = f64::NAN;
            continue;
        }
        let (_, w_neg, _, _, s_wig_pos) = eval_wigner_grid(&rho, nf, grid_n, lim);
        let ent_gap = (s_wig_pos - s_vn).abs();
        records.push([t_cur, s_vn, s_wig_pos, ent_gap, w_neg, purity, dq_dp, mean_n, edge_prob]);
    }

    let first = records[0];
    let last = *records.last().unwrap_or(&first);
    let mut out = Vec::with_capacity(9 + 9 * records.len());
    out.extend_from_slice(&[
        vac_ent_gap,
        first[4],
        last[4],
        first[1],
        last[1],
        last[3],
        last[6],
        max_trace_err,
        records.len() as f64,
    ]);
    for rec in &records {
        out.extend_from_slice(rec);
    }
    out
}

/// Diagnóstico 2 de Reverse Physics (Carcassi, Thrien y Aidala, quant-ph 2026):
/// demuestra la patología topológica de la norma L² estándar del espacio de Hilbert frente a
/// observables físicos no acotados sobre el oscilador armónico 1D (ħ = ω = m = 1).
///
/// Para |ψ_{ε,n}⟩ = √(1 − ε)|0⟩ + √ε|n⟩ (n ∈ {4, 16, 64, 256}), evalúa dos secuencias:
/// - Secuencia A (ε = 0,005 fija): fidelidad F = 0,995 y d_L2 = 0,0707 constantes, mientras
///   Δ⟨H⟩ = ε·n y la distancia de Wasserstein W_1^(q) de la densidad |ψ(q)|² crecen con n.
/// - Secuencia B (ε_n = 0,2/√n → 0): d_L2 → 0 (convergencia en norma L² de Hilbert!), pero
///   Δ⟨H⟩ = 0,2√n diverge, W_1^(q) no se anula y la norma de grafo H¹ ponderada por energía
///   d_{H1} = √(‖δψ‖² + ⟨δψ|H|δψ⟩) detecta la divergencia física.
///
/// Devuelve `[n_a, n_b, max_quad_err]` seguido de 8 bloques de 7 valores:
/// `[n, eps, d_l2, fidelity, delta_h, w1_q, d_h1]`.
pub fn run_reverse_physics_hilbert_topology() -> Vec<f64> {
    let ns = [4usize, 16, 64, 256];
    let max_n = 256usize;
    let n_q = 3000usize;
    let q_lim = 30.0f64;
    let dq = 2.0 * q_lim / n_q as f64;
    let pi_m14 = PI.powf(-0.25);

    // Evaluamos φ_0(q) y φ_n(q) para n ∈ {4, 16, 64, 256} mediante la recurrencia ortonormal
    // estable de Hermite–Gauss (sin desbordamiento ni bajo flujo).
    let mut phi0 = vec![0.0f64; n_q];
    let mut phi_ns = vec![vec![0.0f64; n_q]; ns.len()];
    for i in 0..n_q {
        let q = -q_lim + (i as f64 + 0.5) * dq;
        let p0 = pi_m14 * (-0.5 * q * q).exp();
        phi0[i] = p0;
        let mut prev2 = p0;
        let mut prev1 = 2.0f64.sqrt() * q * p0;
        for k in 1..max_n {
            let kf = k as f64;
            let next = ((2.0 / (kf + 1.0)).sqrt() * q * prev1) - (kf / (kf + 1.0)).sqrt() * prev2;
            prev2 = prev1;
            prev1 = next;
            let n_cur = k + 1;
            for (slot, &target_n) in ns.iter().enumerate() {
                if n_cur == target_n {
                    phi_ns[slot][i] = next;
                }
            }
        }
    }

    // CDF del estado fundamental P_0(q) = |φ_0(q)|²
    let mut cdf0 = vec![0.0f64; n_q];
    let mut acc0 = 0.0;
    for i in 0..n_q {
        acc0 += phi0[i] * phi0[i] * dq;
        cdf0[i] = acc0;
    }

    let mut max_quad_err = 0.0f64;
    let mut eval_state = |slot: usize, eps: f64| -> [f64; 7] {
        let n = ns[slot] as f64;
        let a = (1.0 - eps).sqrt();
        let b = eps.sqrt();
        let d_l2 = (2.0 * (1.0 - a)).max(0.0).sqrt();
        let fidelity = 1.0 - eps;
        let delta_h = eps * n; // exacto: ⟨H⟩ − E_0 = ε·n (también W_1 en espectro de H)
        // Norma de grafo H¹: ‖δψ‖² + ⟨δψ|H|δψ⟩ con δψ = (a − 1)|0⟩ + b|n⟩
        let d0 = a - 1.0;
        let d_h1 = (d0 * d0 * (1.0 + 0.5) + eps * (1.0 + n + 0.5)).sqrt();

        // Integración numérica de la densidad espacial |ψ(q)|²: W_1^(q) y comprobación de Δ⟨q²⟩ = ε·n
        let mut acc = 0.0;
        let mut w1_q = 0.0;
        let mut q2_mean = 0.0;
        let pn = &phi_ns[slot];
        for i in 0..n_q {
            let q = -q_lim + (i as f64 + 0.5) * dq;
            let psi = a * phi0[i] + b * pn[i];
            let prob = psi * psi;
            acc += prob * dq;
            w1_q += (acc - cdf0[i]).abs() * dq;
            q2_mean += q * q * prob * dq;
        }
        let dq2_err = ((q2_mean - 0.5) - eps * n).abs();
        max_quad_err = max_quad_err.max(dq2_err);
        [n, eps, d_l2, fidelity, delta_h, w1_q, d_h1]
    };

    let mut out = vec![ns.len() as f64, ns.len() as f64, 0.0];
    // Secuencia A: ε fija = 0,005
    for slot in 0..ns.len() {
        out.extend_from_slice(&eval_state(slot, 0.005));
    }
    // Secuencia B: ε_n = 0,2 / √n → 0
    for (slot, &n) in ns.iter().enumerate() {
        let eps = 0.2 / (n as f64).sqrt();
        out.extend_from_slice(&eval_state(slot, eps));
    }
    out[2] = max_quad_err;
    out
}

/// Diagnóstico 3 de Reverse Physics (Carcassi, Thrien y Aidala, quant-ph 2026):
/// verifica numéricamente que una medida proyectiva no selectiva (regla de Lüders general con
/// subespacios degenerados) equivale a un proceso de equilibración de Lindblad con disipador
/// hermítico L = √γ·Â, frente al control unitario reversible (γ = 0, H ≠ 0) que conserva S_vN = 0.
///
/// Sistema de M = 6 niveles con observable degenerado Â = U·diag(−1, −1, 0, 0, +1, +1)·Uᵀ en base
/// rotada no diagonal:
/// - Las coherencias entre subespacios distintos decaen exponencialmente hasta 0.
/// - Las coherencias internas dentro de cada bloque degenerado se conservan (Lüders exacto).
/// - Las probabilidades de Born p_k = Tr(P_k ρ) son invariantes exactos.
/// - S_vN(ρ(t)) crece de forma monótona de 0 a H_Born = −Σ_k p_k ln p_k.
///
/// Devuelve cabecera de 10 valores:
/// `[dist_luders_final, deg_coherence_err, born_prob_err, s_vn_init, s_vn_final, h_born_exact,
/// s_monotone_violation, max_trace_err, s_unitary_max, n_pts]`
/// seguida de `n_pts` cuaternas `[t, s_vn, dist_luders, purity]`.
pub fn run_reverse_physics_lindblad_measurement(gamma: f64, t_max: f64) -> Vec<f64> {
    let gamma = clamp_finite(gamma, 0.1, 20.0, 2.5);
    let t_max = clamp_finite(t_max, 0.5, 40.0, 12.0);
    let m = 6usize;
    let m2 = m * m;

    // Matriz ortogonal 6×6 no trivial U mediante producto de rotaciones de Givens
    let mut u = vec![0.0f64; m2];
    for i in 0..m {
        u[i * m + i] = 1.0;
    }
    let givens = [
        (0usize, 1usize, 0.53f64),
        (2, 3, -0.71),
        (4, 5, 0.42),
        (1, 2, 0.88),
        (3, 4, -0.64),
        (0, 5, 0.37),
        (1, 4, -0.49),
    ];
    for &(p, q, th) in &givens {
        let (c, s) = (th.cos(), th.sin());
        for row in 0..m {
            let up = u[row * m + p];
            let uq = u[row * m + q];
            u[row * m + p] = c * up - s * uq;
            u[row * m + q] = s * up + c * uq;
        }
    }

    let eig_a = [-1.0f64, -1.0, 0.0, 0.0, 1.0, 1.0];
    let mut a_op = vec![cx(0.0, 0.0); m2];
    let mut projs = vec![vec![cx(0.0, 0.0); m2]; 3];
    for i in 0..m {
        for j in 0..m {
            let mut sum_a = 0.0;
            for k in 0..m {
                let prod = u[i * m + k] * u[j * m + k];
                sum_a += eig_a[k] * prod;
                projs[k / 2][i * m + j] += cx(prod, 0.0);
            }
            a_op[i * m + j] = cx(sum_a, 0.0);
        }
    }

    // Estado puro inicial |ψ₀⟩ con fases complejas y coherencias en todos los bloques
    let raw_psi = [
        cx(0.42, 0.19),
        cx(-0.27, 0.36),
        cx(0.51, -0.14),
        cx(0.22, 0.31),
        cx(-0.18, -0.25),
        cx(0.24, 0.12),
    ];
    let nrm = raw_psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let psi0: Vec<C> = raw_psi.iter().map(|&z| z / nrm).collect();

    let mut rho0 = vec![cx(0.0, 0.0); m2];
    for i in 0..m {
        for j in 0..m {
            rho0[i * m + j] = psi0[i] * psi0[j].conj();
        }
    }

    // Estado objetivo exacto de Lüders: ρ_Lüders = Σ_k P_k ρ(0) P_k y entropía de Born
    let mut rho_luders = vec![cx(0.0, 0.0); m2];
    let mut born_p = [0.0f64; 3];
    for k in 0..3 {
        let block = mat_mul(&mat_mul(&projs[k], &rho0, m), &projs[k], m);
        let pk: f64 = (0..m).map(|i| block[i * m + i].re).sum();
        born_p[k] = pk;
        for (dst, &val) in rho_luders.iter_mut().zip(&block) {
            *dst += val;
        }
    }
    let h_born_exact: f64 = born_p.iter().filter(|&&p| p > 1e-15).map(|&p| -p * p.ln()).sum();

    let frob_dist = |x: &[C], y: &[C]| -> f64 {
        x.iter().zip(y).map(|(a, b)| (*a - *b).norm_sqr()).sum::<f64>().sqrt()
    };

    // Solución espectral analítica exacta de dρ/dt = γ (Â ρ Â − ½ {Â², ρ}) en la base propia U de Â:
    //   (Uᵀ ρ(t) U)_{pq} = exp(−½ γ (a_p − a_q)² t) · (Uᵀ ρ(0) U)_{pq}.
    // Exactamente CPTP y en O(1) por muestra frente a 12 000 pasos RK4.
    let mut psi_eig = vec![cx(0.0, 0.0); m];
    for p in 0..m {
        let mut s = cx(0.0, 0.0);
        for i in 0..m {
            s += psi0[i] * u[i * m + p];
        }
        psi_eig[p] = s;
    }
    let mut rho_eig0 = vec![cx(0.0, 0.0); m2];
    let mut rho_luders_eig = vec![cx(0.0, 0.0); m2];
    let mut decay_rate = vec![0.0f64; m2];
    for p in 0..m {
        for q in 0..m {
            let v = psi_eig[p] * psi_eig[q].conj();
            rho_eig0[p * m + q] = v;
            let da = eig_a[p] - eig_a[q];
            decay_rate[p * m + q] = 0.5 * gamma * da * da;
            if p / 2 == q / 2 {
                rho_luders_eig[p * m + q] = v;
            }
        }
    }

    let n_samples = 40usize;
    let mut rho_eig = rho_eig0.clone();
    let s_vn_init = von_neumann_entropy_hermitian(&rho_eig, m);
    let mut s_prev = s_vn_init;
    let mut s_monotone_violation = 0.0f64;
    let mut max_trace_err = 0.0f64;
    let mut series: Vec<[f64; 4]> = Vec::with_capacity(n_samples + 1);
    let pur0: f64 = rho_eig.iter().map(|z| z.norm_sqr()).sum();
    series.push([0.0, s_vn_init, frob_dist(&rho_eig, &rho_luders_eig), pur0]);

    for step in 1..=n_samples {
        let t = t_max * (step as f64 / n_samples as f64);
        for idx in 0..m2 {
            let d = decay_rate[idx];
            rho_eig[idx] = if d == 0.0 { rho_eig0[idx] } else { rho_eig0[idx] * (-d * t).exp() };
        }
        let tr: f64 = (0..m).map(|i| rho_eig[i * m + i].re).sum();
        max_trace_err = max_trace_err.max((tr - 1.0).abs());
        let s_cur = von_neumann_entropy_hermitian(&rho_eig, m);
        if s_cur < s_prev {
            s_monotone_violation = s_monotone_violation.max(s_prev - s_cur);
        }
        s_prev = s_cur;
        let pur: f64 = rho_eig.iter().map(|z| z.norm_sqr()).sum();
        series.push([t, s_cur, frob_dist(&rho_eig, &rho_luders_eig), pur]);
    }

    // Rotamos ρ(t_max) de vuelta a la base original: ρ = U ρ_eig Uᵀ
    let u_c: Vec<C> = u.iter().map(|&v| cx(v, 0.0)).collect();
    let mut tmp_u = vec![cx(0.0, 0.0); m2];
    let mut rho = vec![cx(0.0, 0.0); m2];
    mat_mul_into(&u_c, &rho_eig, m, &mut tmp_u);
    mat_mul_dag_hermitian_into(&tmp_u, &u_c, m, &mut rho);
    let tr_final: f64 = (0..m).map(|i| rho[i * m + i].re).sum();
    max_trace_err = max_trace_err.max((tr_final - 1.0).abs());

    let dist_luders_final = frob_dist(&rho, &rho_luders);
    let s_vn_final = von_neumann_entropy_hermitian(&rho, m);
    let mut deg_coherence_err = 0.0f64;
    let mut born_prob_err = 0.0f64;
    for k in 0..3 {
        let blk_f = mat_mul(&mat_mul(&projs[k], &rho, m), &projs[k], m);
        let blk_0 = mat_mul(&mat_mul(&projs[k], &rho0, m), &projs[k], m);
        deg_coherence_err = deg_coherence_err.max(frob_dist(&blk_f, &blk_0));
        let pk_f: f64 = (0..m).map(|i| blk_f[i * m + i].re).sum();
        born_prob_err = born_prob_err.max((pk_f - born_p[k]).abs());
    }

    // Control unitario reversible (γ = 0, H no conmuta con Â): entropía S_vN = 0 constante
    let mut h_ctrl = a_op.clone();
    for i in 0..(m - 1) {
        h_ctrl[i * m + (i + 1)] += cx(0.35, 0.12);
        h_ctrl[(i + 1) * m + i] += cx(0.35, -0.12);
    }
    let mut s_unitary_max = 0.0f64;
    for frac in [0.25f64, 0.5, 0.75, 1.0] {
        let m_iht: Vec<C> = h_ctrl.iter().map(|&z| cx(0.0, -frac * t_max) * z).collect();
        let u_t = expm_c64(&m_iht, m);
        let u_dag = mat_dag(&u_t, m);
        let rho_u = mat_mul(&mat_mul(&u_t, &rho0, m), &u_dag, m);
        s_unitary_max = s_unitary_max.max(von_neumann_entropy_hermitian(&rho_u, m));
    }

    let mut out = Vec::with_capacity(10 + 4 * series.len());
    out.extend_from_slice(&[
        dist_luders_final,
        deg_coherence_err,
        born_prob_err,
        s_vn_init,
        s_vn_final,
        h_born_exact,
        s_monotone_violation,
        max_trace_err,
        s_unitary_max,
        series.len() as f64,
    ]);
    for pt in &series {
        out.extend_from_slice(pt);
    }
    out
}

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

// ================================================================== 4. Superoscilación de tiempo propio (Aharonov y Elitzur, 2026)

/// Amplitud de supervivencia A(τ) para línea lorentziana con corte lorentziano Λ (Ec. 17 de
/// arXiv:2611.12971): `A(τ) = [Λ exp(−Γ|τ|/2) − (Γ/2) exp(−Λ|τ|)] / (Λ − Γ/2)`.
#[inline]
pub(crate) fn lorentz_cutoff_survival(tau: f64, gamma: f64, lambda: f64) -> f64 {
    let t = tau.abs();
    let hg = 0.5 * gamma;
    let diff = lambda - hg;
    if diff.abs() <= 1e-12 * (lambda + hg).max(1.0) {
        let avg = 0.5 * (lambda + hg);
        (1.0 + avg * t) * (-avg * t).exp()
    } else {
        (lambda * (-hg * t).exp() - hg * (-lambda * t).exp()) / diff
    }
}

/// Déficit exacto `1 − A(τ)` sin cancelación catastrófica para `Λ|τ| ≪ 1` (incluso δ ~ 10⁻²⁵):
/// el término lineal en `τ` se cancela analíticamente, dejando `½ ΔH² τ² = ¼ Γ Λ τ² + O(τ³)`.
#[inline]
pub(crate) fn lorentz_cutoff_one_minus_a(tau: f64, gamma: f64, lambda: f64) -> f64 {
    let t = tau.abs();
    let hg = 0.5 * gamma;
    let lt = lambda * t;
    if lt < 1.0e-3 && hg * t < 1.0e-3 {
        // Serie exacta: (Λ(1 − e^{−gt}) − hg(1 − e^{−lt})) / (Λ − hg)
        //   = hg·Λ·t²/2 · [1 − (Λ + hg) t / 3 + (Λ² + Λ·hg + hg²) t² / 12 − …]
        let s1 = (lambda + hg) * t / 3.0;
        let s2 = (lambda * lambda + lambda * hg + hg * hg) * t * t / 12.0;
        let s3 = (lambda * lambda * lambda + lambda * lambda * hg + lambda * hg * hg + hg * hg * hg) * t * t * t / 60.0;
        0.5 * hg * lambda * t * t * (1.0 - s1 + s2 - s3)
    } else {
        let diff = lambda - hg;
        if diff.abs() <= 1e-12 * (lambda + hg).max(1.0) {
            let avg = 0.5 * (lambda + hg);
            1.0 - (1.0 + avg * t) * (-avg * t).exp()
        } else {
            (-lambda * (-hg * t).exp_m1() + hg * (-lt).exp_m1()) / diff
        }
    }
}

#[inline]
fn sinhc(u: f64) -> f64 {
    let a = u.abs();
    if a < 1.0e-4 {
        let u2 = u * u;
        1.0 + u2 / 6.0 + (u2 * u2) / 120.0
    } else {
        u.sinh() / u
    }
}

/// Evalúa exactamente la fracción excitada post-seleccionada `p_exc(f)` (Ec. 15–16 de
/// arXiv:2611.12971) para 2 ramas (`α_{1,2} = ᾱ ∓ δ`, `c_{1,2} = (1 ∓ K)/2`, `α_w = ᾱ − Kδ`)
/// y `n_atoms` átomos idénticos en la celda, devolviendo `(p_exc, denom, p_f_exact)`.
/// Usa la identidad exacta con `sinhc(u) = sinh(u)/u` y `expm1` para evitar cancelación
/// catastrófica tanto en el numerador como en el denominador hasta `δ ~ 10⁻²⁵`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn two_branch_lorentz_p_exc(
    tau_0: f64,
    t_run: f64,
    alpha_bar: f64,
    delta: f64,
    alpha_w: f64,
    gamma: f64,
    lambda: f64,
    n_atoms: f64,
) -> (f64, f64, f64) {
    if !delta.is_finite() || delta <= 0.0 || !lambda.is_finite() || !gamma.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let k_amp = (alpha_bar - alpha_w) / delta.max(1e-30);
    let t_mid = tau_0 + alpha_bar * t_run;
    let h = (delta * t_run).abs();
    let hg = 0.5 * gamma;
    let num_amp = if t_mid > h && lambda > hg + 1e-12 * (lambda + hg).max(1.0) {
        // Identidad analítica exacta sin cancelación para T > h > 0:
        //   ½(A(T−h) + A(T+h)) + ½K(A(T−h) − A(T+h))
        let den_lg = lambda - hg;
        let e_g = (-hg * t_mid).exp();
        let e_l = (-lambda * t_mid).exp();
        let sym = (lambda * e_g * (hg * h).cosh() - hg * e_l * (lambda * h).cosh()) / den_lg;
        let sh_g = sinhc(hg * h);
        let sh_l = sinhc(lambda * h);
        let diff_bracket = e_g * ((sh_g - sh_l) - sh_l * (-den_lg * t_mid).exp_m1());
        let antisym = (alpha_bar - alpha_w) * t_run * (hg * lambda / den_lg) * diff_bracket;
        sym + antisym
    } else {
        let a1 = lorentz_cutoff_survival(t_mid - h, gamma, lambda);
        let a2 = lorentz_cutoff_survival(t_mid + h, gamma, lambda);
        0.5 * (a1 + a2) + 0.5 * k_amp * (a1 - a2)
    };
    let num = num_amp * num_amp;
    // Solapamiento entre ramas para N átomos: 1 − (1 − ε)^N = −expm1(N · ln1p(−ε)), sin cancelación
    let eps = lorentz_cutoff_one_minus_a(2.0 * delta * t_run, gamma, lambda).clamp(0.0, 1.0);
    let one_minus_a_n = if eps >= 1.0 {
        if n_atoms > 0.0 { 1.0 } else { 0.0 }
    } else {
        -(n_atoms * (-eps).ln_1p()).exp_m1()
    };
    let denom = (1.0 + 0.5 * (k_amp * k_amp - 1.0) * one_minus_a_n).max(1e-30);
    let p_exc = (num / denom).clamp(0.0, 1.0);
    // Probabilidad exacta de post-selección para preparación óptima |⟨f|i⟩|² = 1/(1 + K²):
    let pf_exact = denom / (1.0 + k_amp * k_amp);
    (p_exc, denom, pf_exact)
}

/// Baño unitario microscópico discreto en red 1D (cadena tight-binding de `m_bath` sitios con
/// salto `j_hop` ⇒ espectro estrictamente acotado `|E| ≤ 2 J_hop`, acoplado al átomo con fuerza `g`).
/// Devuelve `(autovalores E_ν, pesos |⟨e,0|E_ν⟩|²)` mediante `diag_sym_tridiag` O(N²).
pub(crate) fn build_bounded_lattice_bath_spectrum(m_bath: usize, j_hop: f64, g_coup: f64) -> (Vec<f64>, Vec<f64>) {
    let dim = m_bath + 1;
    let alphas = vec![0.0f64; dim];
    let mut betas = vec![-j_hop; m_bath];
    if m_bath > 0 {
        // Sitio 0 = átomo excitado |e, 0⟩; sitios 1..=m_bath = modos de red del campo de radiación
        betas[0] = g_coup;
    }
    let (evals, evecs) = diag_sym_tridiag(&alphas, &betas);
    let mut weights = Vec::with_capacity(dim);
    for vec in evecs.iter().take(dim) {
        let c0 = vec[0];
        weights.push(c0 * c0);
    }
    (evals, weights)
}

/// Evalúa exactamente la amplitud de supervivencia compleja `A_lat(τ) = Σ_ν w_ν exp(−i E_ν τ)`
/// sobre el espectro discreto acotado.
#[inline]
pub(crate) fn eval_lattice_survival(evals: &[f64], weights: &[f64], tau: f64) -> C {
    let mut re = 0.0;
    let mut im = 0.0;
    for (&e, &w) in evals.iter().zip(weights.iter()) {
        let (s, c) = (e * tau).sin_cos();
        re += w * c;
        im -= w * s;
    }
    cx(re, im)
}

/// Evalúa la evolución condicional superoscilatoria de Berry con `n_steps + 1` ramas estrictamente
/// hacia delante `α_k = ᾱ + δ·(2k − N)/N` (Ec. 5 y Ec. 15 de arXiv:2611.12971) sobre el baño
/// unitario de red acotado. Devuelve `(p_exc, denom, p_f_opt, kappa_1)`.
#[allow(clippy::too_many_arguments)]
fn berry_n_branch_lattice_eval(
    evals: &[f64],
    weights: &[f64],
    tau_0: f64,
    t_run: f64,
    alpha_bar: f64,
    delta: f64,
    alpha_w: f64,
    n_steps: usize,
) -> (f64, f64, f64, f64) {
    let n = n_steps.max(1);
    let a = (alpha_w - alpha_bar) / delta.max(1e-12);
    let p_plus = 0.5 * (1.0 + a);
    let p_minus = 0.5 * (1.0 - a);
    // Suma L1 exacta κ₁ = Σ_k |c_k| con c_k = C(N, k) p_plus^k p_minus^{N-k}
    let mut binom = 1.0f64;
    let mut kappa_1 = 0.0f64;
    for k in 0..=n {
        if k > 0 {
            binom = binom * (n + 1 - k) as f64 / k as f64;
        }
        let ck = binom * p_plus.powi(k as i32) * p_minus.powi((n - k) as i32);
        kappa_1 += ck.abs();
    }
    // Evaluación directa en base de autoestados (exacta y sin coste cuadrático en N):
    //   g(E) = Σ_k c_k exp(−i α_k E t) = exp(−i ᾱ E t) · (cos(δ E t / N) − i a sin(δ E t / N))^N
    //   Numerador = |Σ_ν w_ν g(E_ν) exp(−i E_ν τ_0)|²
    //   Denominador = Σ_ν w_ν |g(E_ν)|²
    // (Equivalente algebraicamente a la Ec. 15, pero con máxima estabilidad en f64!)
    let mut num_re = 0.0;
    let mut num_im = 0.0;
    let mut denom = 0.0;
    for (&e, &w) in evals.iter().zip(weights.iter()) {
        let theta = delta * e * t_run / n as f64;
        let (st, ct) = theta.sin_cos();
        let base = cx(ct, -a * st);
        // base^n por exponenciación binaria
        let mut pow = cx(1.0, 0.0);
        let mut b = base;
        let mut p = n;
        while p > 0 {
            if p & 1 == 1 {
                pow *= b;
            }
            b *= b;
            p >>= 1;
        }
        let (sb, cb) = (alpha_bar * e * t_run).sin_cos();
        let g_e = pow * cx(cb, -sb);
        denom += w * g_e.norm_sqr();
        let (s0, c0) = (e * tau_0).sin_cos();
        let prod = g_e * cx(c0, -s0);
        num_re += w * prod.re;
        num_im += w * prod.im;
    }
    let num = num_re * num_re + num_im * num_im;
    let p_exc = if denom > 1e-30 { (num / denom).clamp(0.0, 1.0) } else { 0.0 };
    // Probabilidad óptima de post-selección P_f = denom / (Σ |c_k|)² (saturando Cauchy–Schwarz)
    let pf_opt = denom / (kappa_1 * kappa_1).max(1e-30);
    (p_exc, denom, pf_opt, kappa_1)
}

/// Prioridad 2 (Aharonov y Elitzur, arXiv:2611.12971):
/// 1) Reproducción exacta de la Fig. 2 con amplitud lorentziana con corte Λ (`τ_c = 1/Λ`):
///    testigo proyectivo `p_exc(f) > |A(τ_0)|²` con 2 ramas, cruce en `τ_0 ≈ 1,2 τ_c`, fracaso
///    inmediato en el control estrictamente Markoviano (Lindblad, Λ → ∞), umbral informacional
///    de `N_atoms` (Ec. 23) y conservación del ensamble total / Cauchy–Schwarz (Ec. 24).
/// 2) Baño unitario microscópico de red 1D (`M = 80`, espectro estrictamente acotado `|E| ≤ 2 J_b`):
///    a `τ_0 = 4 τ_c` (pasado el tiempo de memoria), 2 ramas fracasan, mientras la superoscilación
///    de Berry de `N` ramas recupera el testigo a coste exponencial `P_f ∝ |a|^{-2N}`.
pub fn run_proper_time_superoscillation(lambda_ratio: f64, n_multi: usize) -> Vec<f64> {
    let gamma = 1.0f64;
    let lr = clamp_finite(lambda_ratio, 100.0, 1.0e6, 1.0e4);
    let lambda = lr * gamma;
    let tau_c = 1.0 / lambda;
    let delta = 1.0e-6;
    let alpha_bar = 1.0;

    // 1. Curva logarítmica tipo Fig. 2: τ_0 / τ_c ∈ [10⁻², 10³] con t = τ_0 / 10 y α_w t = −τ_0
    let n_curve = 31usize;
    let mut curve = Vec::with_capacity(3 * n_curve);
    let mut prev_ratio = 0.0f64;
    let mut prev_margin = 0.0f64;
    let mut tau_cross_over_tau_c = f64::NAN;
    for i in 0..n_curve {
        let log_r = -2.0 + 5.0 * i as f64 / (n_curve - 1) as f64;
        let ratio = 10.0f64.powf(log_r);
        let tau_0 = ratio * tau_c;
        let t_run = 0.1 * tau_0;
        let alpha_w = -tau_0 / t_run;
        let a_ins = lorentz_cutoff_survival(tau_0, gamma, lambda);
        let p_ins = a_ins * a_ins;
        let dec_ins = (1.0 - p_ins).max(1e-16);
        let (p_post, _, _) = two_branch_lorentz_p_exc(tau_0, t_run, alpha_bar, delta, alpha_w, gamma, lambda, 1.0);
        let dec_post = (1.0 - p_post).max(1e-16);
        let margin = p_post - p_ins;
        if i > 0 && prev_margin > 0.0 && margin <= 0.0 && tau_cross_over_tau_c.is_nan() {
            // Bisección fina del cruce exacto p_exc(f) = |A(τ_0)|²
            let mut lo = prev_ratio;
            let mut hi = ratio;
            for _ in 0..45 {
                let mid = 0.5 * (lo + hi);
                let tm = mid * tau_c;
                let tr = 0.1 * tm;
                let am = lorentz_cutoff_survival(tm, gamma, lambda);
                let (pm, _, _) = two_branch_lorentz_p_exc(tm, tr, alpha_bar, delta, -tm / tr, gamma, lambda, 1.0);
                if pm > am * am {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            tau_cross_over_tau_c = 0.5 * (lo + hi);
        }
        prev_ratio = ratio;
        prev_margin = margin;
        curve.extend_from_slice(&[log_r, dec_ins.log10(), dec_post.log10()]);
    }

    // Puntos de referencia corto (0,2 τ_c) y largo (100 τ_c)
    let eval_at = |ratio: f64| -> (f64, f64, f64) {
        let t0 = ratio * tau_c;
        let tr = 0.1 * t0;
        let a0 = lorentz_cutoff_survival(t0, gamma, lambda);
        let (pp, _, pf) = two_branch_lorentz_p_exc(t0, tr, alpha_bar, delta, -t0 / tr, gamma, lambda, 1.0);
        (1.0 - a0 * a0, 1.0 - pp, pf)
    };
    let (p_dec_ins_short, p_dec_post_short, pf_short) = eval_at(0.2);
    let (p_dec_ins_long, p_dec_post_long, _) = eval_at(100.0);

    // Control estrictamente Markoviano (Lindblad puro: A(τ) = exp(−Γ|τ|/2), Λ → ∞):
    // 1 − A(2δt) = Γδt es LINEAL en δt ⇒ denominador ~ 1 + ½ K² Γ δ t = 1 + ½ K (ᾱ − α_w) Γ t ≫ 1!
    let t0_m = 0.2 * tau_c;
    let tr_m = 0.1 * t0_m;
    let k_m = (alpha_bar + t0_m / tr_m) / delta;
    // Evaluar sin cancelación catastrófica en `λ_ratio ~ 1e6`: a₁ − a₂ = 2·a_mid·sinh(u)
    let a_mid_m = (-0.5 * gamma * (t0_m + alpha_bar * tr_m)).exp();
    let u_m = 0.5 * gamma * delta * tr_m;
    let amp_m = a_mid_m * (u_m.cosh() + k_m * u_m.sinh());
    let num_m = amp_m * amp_m;
    let den_m = 1.0 + 0.5 * (k_m * k_m - 1.0) * (-(-gamma * delta * tr_m).exp_m1());
    let p_exc_markov = num_m / den_m;
    let markov_margin = p_exc_markov - (-gamma * t0_m).exp();

    // Umbral informacional de N átomos (Ec. 23) en τ_0 = 0,5 τ_c:
    let t0_na = 0.5 * tau_c;
    let tr_na = 0.1 * t0_na;
    let aw_na = -t0_na / tr_na;
    let dh2 = 0.5 * gamma * lambda;
    let n_atom_crit = 1.0 / (dh2 * ((alpha_bar - aw_na) * tr_na).powi(2)).max(1e-30);
    let (p_exc_1atom, _, _) = two_branch_lorentz_p_exc(t0_na, tr_na, alpha_bar, delta, aw_na, gamma, lambda, 1.0);
    let (p_exc_over_ncrit, _, _) =
        two_branch_lorentz_p_exc(t0_na, tr_na, alpha_bar, delta, aw_na, gamma, lambda, 4.0 * n_atom_crit);

    // Cota termodinámica de Cauchy–Schwarz / no-señalización (Ec. 24) en τ_0 = 0,2 τ_c:
    let t0_cs = 0.2 * tau_c;
    let tr_cs = 0.1 * t0_cs;
    let a_b1 = lorentz_cutoff_survival(t0_cs + (alpha_bar - delta) * tr_cs, gamma, lambda);
    let a_b2 = lorentz_cutoff_survival(t0_cs + (alpha_bar + delta) * tr_cs, gamma, lambda);
    let p_exc_ensemble = 0.5 * (a_b1 * a_b1 + a_b2 * a_b2);
    let p_joint_post_exc = pf_short * (1.0 - p_dec_post_short);
    let cauchy_schwarz_margin = p_exc_ensemble - p_joint_post_exc;

    // 2. Baño unitario microscópico discreto en red 1D (M = 80, J_b = 1, g = 0,55, |E| ≤ 2,0):
    let (evals, weights) = build_bounded_lattice_bath_spectrum(80, 1.0, 0.55);
    let lat_tau_c = 0.5; // 1 / Λ_lat con Λ_lat = 2 J_b = 2,0
    let lat_tau_0 = 2.0; // 4 · τ_c (pasado el tiempo de memoria del baño discreto)
    let lat_t_run = 1.0;
    let lat_alpha_bar = 1.0;
    let lat_delta = 0.9; // todas las ramas en [0,1; 1,9] > 0 (estrictamente hacia delante)
    let lat_alpha_w = -lat_tau_0 / lat_t_run; // −2,0 (reversión completa α_w t = −τ_0)
    let lat_p_exc_ins = eval_lattice_survival(&evals, &weights, lat_tau_0).norm_sqr();
    let (lat_p_exc_2br, _, lat_pf_2br, _) =
        berry_n_branch_lattice_eval(&evals, &weights, lat_tau_0, lat_t_run, lat_alpha_bar, lat_delta, lat_alpha_w, 1);
    let nm = n_multi.clamp(6, 12);
    let (lat_p_exc_multi, _, lat_pf_multi, lat_kappa1_multi) =
        berry_n_branch_lattice_eval(&evals, &weights, lat_tau_0, lat_t_run, lat_alpha_bar, lat_delta, lat_alpha_w, nm);

    let mut out = Vec::with_capacity(20 + curve.len());
    out.extend_from_slice(&[
        lr,
        tau_cross_over_tau_c,
        p_dec_ins_short,
        p_dec_post_short,
        p_dec_ins_long,
        p_dec_post_long,
        markov_margin,
        n_atom_crit,
        p_exc_1atom,
        p_exc_over_ncrit,
        cauchy_schwarz_margin,
        lat_tau_c,
        lat_p_exc_ins,
        lat_p_exc_2br,
        lat_p_exc_multi,
        lat_pf_2br.max(1e-300).log10(),
        lat_pf_multi.max(1e-300).log10(),
        lat_kappa1_multi,
        n_curve as f64,
        nm as f64,
    ]);
    out.extend_from_slice(&curve);
    out
}

#[cfg(test)]
mod ola1_matmul_tests {
    use super::*;

    #[test]
    fn matmul_undersized_slices_do_not_panic() {
        let a = vec![cx(1.0, 0.0); 3];
        let b = vec![cx(1.0, 0.0); 4];
        let mut out = vec![cx(2.0, 0.0); 4];
        mat_mul_into(&a, &b, 2, &mut out);
        mat_mul_dag_hermitian_into(&a, &b, 2, &mut out);
        assert_eq!(out[0], cx(2.0, 0.0));
    }

    #[test]
    fn cptp_prepare_failure_invalidates_overwritten_slot_cache() {
        // CRIT-02: tras poblar ambas ranuras LRU con h1 y h2, un fallo en prepare(h3)
        // sobre la ranura `other` debe invalidar `cached_h` para evitar falsos *cache hits*
        // con operadores de Kraus híbridos al reutilizar h2.
        let nf = 6usize;
        let nf2 = nf * nf;
        let mut h_diag = vec![cx(0.0, 0.0); nf2];
        for i in 0..nf {
            h_diag[i * nf + i] = cx(i as f64 + 0.5, 0.0);
        }
        let mut ldag_a = vec![cx(0.0, 0.0); nf2];
        let mut ldag_ad = vec![cx(0.0, 0.0); nf2];
        for i in 0..nf {
            ldag_a[i * nf + i] = cx(i as f64, 0.0);
            if i + 1 < nf {
                ldag_ad[i * nf + i] = cx((i + 1) as f64, 0.0);
            }
        }
        let jumps_diag = [
            LindbladJump { kind: JumpKind::Annihilate, rate: 0.4, ldag_l: &ldag_a },
            LindbladJump { kind: JumpKind::Create, rate: 0.15, ldag_l: &ldag_ad },
        ];
        let mut sc = LindbladScratch::new(nf);
        let mut stepper = CptpLindbladStepper::new(nf);
        assert!(stepper.prepare(0.01, Some(&h_diag), &jumps_diag, &mut sc));
        assert!(stepper.prepare(0.02, Some(&h_diag), &jumps_diag, &mut sc));
        assert!(stepper.prepare(0.01, Some(&h_diag), &jumps_diag, &mut sc));
        // Ahora active=0 (h=0.01) y other=1 (h=0.02); h3=5.0 sobrescribe slot 1 y falla en r_ii.
        let recomputes_before = stepper.prepare_recomputes;
        assert!(!stepper.prepare(5.0, Some(&h_diag), &jumps_diag, &mut sc));
        assert!(
            stepper.slots[1].cached_h <= 0.0,
            "la ranura sobrescrita debe quedar invalidada tras fallo de prepare"
        );
        // Al pedir de nuevo h2=0.02 DEBE recomputar (no usar caché corrupto) y coincidir con un stepper fresco.
        assert!(stepper.prepare(0.02, Some(&h_diag), &jumps_diag, &mut sc));
        assert_eq!(stepper.prepare_recomputes, recomputes_before + 2);

        let mut rho = vec![cx(0.0, 0.0); nf2];
        rho[2 * nf + 2] = cx(0.6, 0.0);
        rho[3 * nf + 3] = cx(0.4, 0.0);
        rho[2 * nf + 3] = cx(0.2, -0.1);
        rho[3 * nf + 2] = cx(0.2, 0.1);
        let mut out_cached = vec![cx(0.0, 0.0); nf2];
        let mut out_fresh = vec![cx(0.0, 0.0); nf2];
        stepper.step(&rho, &mut out_cached, 0.02, &jumps_diag, &mut sc);

        let mut fresh = CptpLindbladStepper::new(nf);
        assert!(fresh.prepare(0.02, Some(&h_diag), &jumps_diag, &mut sc));
        fresh.step(&rho, &mut out_fresh, 0.02, &jumps_diag, &mut sc);

        let tr: f64 = (0..nf).map(|i| out_cached[i * nf + i].re).sum();
        assert!((tr - 1.0).abs() < 1e-12, "CPTP trace drift: {tr}");
        let max_diff = out_cached
            .iter()
            .zip(&out_fresh)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-12, "cached Kraus diverged from fresh stepper: {max_diff}");

        // También verificar la ruta no diagonal (PositionQ + H no diagonal)
        let mut q2 = vec![cx(0.0, 0.0); nf2];
        for i in 0..nf {
            q2[i * nf + i] = cx(i as f64 + 0.5, 0.0);
            if i + 2 < nf {
                let c = 0.5 * (((i + 1) * (i + 2)) as f64).sqrt();
                q2[i * nf + (i + 2)] = cx(c, 0.0);
                q2[(i + 2) * nf + i] = cx(c, 0.0);
            }
        }
        let jumps_nd = [LindbladJump { kind: JumpKind::PositionQ, rate: 0.3, ldag_l: &q2 }];
        let mut st_nd = CptpLindbladStepper::new(nf);
        assert!(st_nd.prepare(0.005, Some(&h_diag), &jumps_nd, &mut sc));
        assert!(st_nd.prepare(0.01, Some(&h_diag), &jumps_nd, &mut sc));
        assert!(st_nd.prepare(0.005, Some(&h_diag), &jumps_nd, &mut sc));
        assert!(!st_nd.prepare(10.0, Some(&h_diag), &jumps_nd, &mut sc));
        assert!(st_nd.slots[1].cached_h <= 0.0);
        assert!(st_nd.prepare(0.01, Some(&h_diag), &jumps_nd, &mut sc));
        let mut nd_out = vec![cx(0.0, 0.0); nf2];
        st_nd.step(&rho, &mut nd_out, 0.01, &jumps_nd, &mut sc);
        let tr_nd: f64 = (0..nf).map(|i| nd_out[i * nf + i].re).sum();
        assert!((tr_nd - 1.0).abs() < 1e-12, "non-diag CPTP trace drift: {tr_nd}");
    }
}
