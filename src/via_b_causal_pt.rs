//! Fase 18 — Vía B: Gravedad cuántica de conjuntos causales 2D acoplada a materia cuántica de
//! Sorkin–Johnston y control de Ising mediante *Parallel Tempering* (intercambio de réplicas en β),
//! soporte hasta N = 128 elementos con máscaras `u128`, empaquetado de columnas para Cholesky rápido,
//! diagnóstico riguroso (τ_int de Madras–Sokal, *block bootstrap*, susceptibilidad χ_S, calor
//! específico C_v y cumulante de Binder) y escalado de tamaño finito β_c(N, N_f).

use crate::research_io::{block_bootstrap_mean_err, integrated_autocorr_time, lin_fit_r2, susceptibility_cv_binder};
use crate::rng::SplitMix64;
use crate::util::{clamp_finite, mm_dim_2d, par_map};
use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

/// Workspace reutilizable para evitar asignaciones de heap en el bucle interno de Monte Carlo.
pub(crate) struct OrderEvalScratch {
    gr: Vec<f64>,
    d_col: Vec<f64>,
    mat: Vec<f64>,
}

impl OrderEvalScratch {
    pub(crate) fn new(n: usize, need_matter: bool) -> Self {
        let len = if need_matter { n.saturating_mul(n) } else { 0 };
        Self {
            gr: vec![0.0; len],
            d_col: vec![0.0; len],
            mat: vec![0.0; len],
        }
    }
}

/// Métricas exactas de un 2-orden causal 2D: acción de Benincasa–Dowker `S_BD`, acción cuántica
/// de Sorkin–Johnston `S_mat` y número de relaciones causales `n_rel`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Causal2OrderMetrics {
    pub s_bd: f64,
    pub s_mat: f64,
    pub n_rel: usize,
}

/// Máscara de bits para relaciones causales en 2-órdenes (monomorfizada a `u64` para N ≤ 64 y `u128` hasta N ≤ 128).
trait CausalBitMask: Copy + Eq + std::ops::BitAnd<Output = Self> + std::ops::BitOrAssign {
    const ZERO: Self;
    fn bit(idx: usize) -> Self;
    fn is_zero(self) -> bool;
    fn has_bit(self, idx: usize) -> bool;
    fn pop_lsb(&mut self) -> usize;
    fn ones(self) -> u32;
}

impl CausalBitMask for u64 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn bit(idx: usize) -> Self {
        1u64 << idx
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn has_bit(self, idx: usize) -> bool {
        ((self >> idx) & 1) != 0
    }
    #[inline(always)]
    fn pop_lsb(&mut self) -> usize {
        let j = self.trailing_zeros() as usize;
        *self &= *self - 1;
        j
    }
    #[inline(always)]
    fn ones(self) -> u32 {
        self.count_ones()
    }
}

impl CausalBitMask for u128 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn bit(idx: usize) -> Self {
        1u128 << idx
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn has_bit(self, idx: usize) -> bool {
        ((self >> idx) & 1) != 0
    }
    #[inline(always)]
    fn pop_lsb(&mut self) -> usize {
        let j = self.trailing_zeros() as usize;
        *self &= *self - 1;
        j
    }
    #[inline(always)]
    fn ones(self) -> u32 {
        self.count_ones()
    }
}

#[inline]
fn build_fut_past<M: CausalBitMask, const CAP: usize>(perm: &[usize]) -> ([M; CAP], [M; CAP], usize) {
    let n = perm.len();
    let mut fut = [M::ZERO; CAP];
    let mut past = [M::ZERO; CAP];
    let mut n_rel = 0usize;
    for i in 0..n {
        let pi = perm[i];
        let mut fi = M::ZERO;
        for (j, &pj) in perm.iter().enumerate().skip(i + 1) {
            if pi < pj {
                fi |= M::bit(j);
                past[j] |= M::bit(i);
                n_rel += 1;
            }
        }
        fut[i] = fi;
    }
    (fut, past, n_rel)
}

#[inline]
fn count_bd_intervals<M: CausalBitMask>(n: usize, fut: &[M], past: &[M]) -> (i64, i64, i64) {
    let (mut n1, mut n2, mut n3) = (0i64, 0i64, 0i64);
    for &fi in fut.iter().take(n) {
        let mut mask = fi;
        while !mask.is_zero() {
            let j = mask.pop_lsb();
            match (fi & past[j]).ones() {
                0 => n1 += 1,
                1 => n2 += 1,
                2 => n3 += 1,
                _ => {}
            }
        }
    }
    (n1, n2, n3)
}

#[inline]
fn eval_2order_bd_only_typed<M: CausalBitMask, const CAP: usize>(perm: &[usize]) -> (f64, usize, usize) {
    let (fut, past, n_rel) = build_fut_past::<M, CAP>(perm);
    let (n1, n2, n3) = count_bd_intervals(perm.len(), &fut, &past);
    let s_bd = (perm.len() as i64 - 2 * n1 + 4 * n2 - 2 * n3) as f64;
    (s_bd, n_rel, n1 as usize)
}

#[inline]
fn eval_2order_bd_and_sj_typed<M: CausalBitMask, const CAP: usize>(
    perm: &[usize],
    c_mass: f64,
    gr_hint: Option<(&[f64], usize, usize)>,
    gr: &mut [f64],
    d_col: &mut [f64],
) -> (f64, usize) {
    let n = perm.len();
    let (fut, past, n_rel) = build_fut_past::<M, CAP>(perm);
    let (n1, n2, n3) = count_bd_intervals(n, &fut, &past);
    if c_mass == 0.0 {
        // Caso exacto sin masa: G_R = ½ C ⇒ Δ_{ij} = +½ si i ≺ j, −½ si j ≺ i (O(N²), evita bucle O(N³)).
        for (i, &fi) in fut.iter().enumerate().take(n) {
            let mut mask = fi;
            while !mask.is_zero() {
                let j = mask.pop_lsb();
                d_col[j * n + i] = 0.5;
                d_col[i * n + j] = -0.5;
            }
        }
    } else if let Some((gr_prev, lo, hi)) = gr_hint {
        // Tras una transposición (lo, hi) con lo < hi, G_R(i, j) solo depende del subposet en [i, j]:
        // las 3 regiones disjuntas `j < lo`, `lo < i < j < hi` y `hi < i < j` permanecen bit a bit intactas (P2-10).
        let n2_len = n * n;
        gr[..n2_len].copy_from_slice(&gr_prev[..n2_len]);
        for j in lo.max(1)..n {
            let pj = past[j];
            let gr_col = &mut gr[(j * n)..((j + 1) * n)];
            let i_start = if j < hi {
                lo.min(j - 1)
            } else if j == hi {
                hi - 1
            } else {
                hi
            };
            for i in (0..=i_start).rev() {
                if !pj.has_bit(i) {
                    gr_col[i] = 0.0;
                    continue;
                }
                let mut val = 0.5;
                let mut mid = fut[i] & pj;
                while !mid.is_zero() {
                    let k = mid.pop_lsb();
                    val -= c_mass * gr_col[k];
                }
                gr_col[i] = val;
            }
        }
        for (i, &fi) in fut.iter().enumerate().take(n) {
            let mut mask = fi;
            while !mask.is_zero() {
                let j = mask.pop_lsb();
                let g = gr[j * n + i];
                d_col[j * n + i] = g;
                d_col[i * n + j] = -g;
            }
        }
    } else {
        for j in 1..n {
            let pj = past[j];
            let gr_col = &mut gr[(j * n)..((j + 1) * n)];
            for i in (0..j).rev() {
                if !pj.has_bit(i) {
                    continue;
                }
                let mut val = 0.5;
                let mut mid = fut[i] & pj;
                while !mid.is_zero() {
                    let k = mid.pop_lsb();
                    val -= c_mass * gr_col[k];
                }
                gr_col[i] = val;
            }
        }
        for (i, &fi) in fut.iter().enumerate().take(n) {
            let mut mask = fi;
            while !mask.is_zero() {
                let j = mask.pop_lsb();
                let g = gr[j * n + i];
                d_col[j * n + i] = g;
                d_col[i * n + j] = -g;
            }
        }
    }
    ((n as i64 - 2 * n1 + 4 * n2 - 2 * n3) as f64, n_rel)
}

#[inline]
fn eval_2order_ising_typed<M: CausalBitMask, const CAP: usize>(perm: &[usize], spins: &[i8]) -> (f64, f64, usize) {
    let n = perm.len();
    let (fut, past, n_rel) = build_fut_past::<M, CAP>(perm);
    let (mut n1, mut n2, mut n3) = (0i64, 0i64, 0i64);
    let mut e_ising = 0i64;
    for i in 0..n {
        let si = spins[i] as i64;
        let mut mask = fut[i];
        while !mask.is_zero() {
            let j = mask.pop_lsb();
            match (fut[i] & past[j]).ones() {
                0 => {
                    n1 += 1;
                    e_ising -= si * spins[j] as i64;
                }
                1 => n2 += 1,
                2 => n3 += 1,
                _ => {}
            }
        }
    }
    let s_bd = (n as i64 - 2 * n1 + 4 * n2 - 2 * n3) as f64;
    (s_bd, e_ising as f64, n_rel)
}

/// Evalúa solo `(S_BD, n_rel, n1)` en un 2-orden `perm` (ruta rápida `u64` para N ≤ 64, `u128` hasta 128).
#[inline]
pub(crate) fn eval_2order_bd_only(perm: &[usize]) -> (f64, usize, usize) {
    let n = perm.len();
    if n == 0 {
        return (0.0, 0, 0);
    }
    if n > 128 {
        return (f64::NAN, 0, 0);
    }
    if n <= 64 {
        eval_2order_bd_only_typed::<u64, 64>(perm)
    } else {
        eval_2order_bd_only_typed::<u128, 128>(perm)
    }
}

/// Evalúa en un 2-orden `perm` (hasta N = 128, con ruta rápida `u64` para N ≤ 64):
///   - S_BD = N − 2 N₁ + 4 N₂ − 2 N₃ (acción exacta de Benincasa–Dowker),
///   - número de relaciones causales `n_rel` y enlaces `n1`,
///   - acción cuántica de 1 lazo de Sorkin–Johnston S_mat = ½ ln det(I + Δ^T Δ) (solo si `need_matter`).
pub(crate) fn eval_2order_bd_and_sj(
    perm: &[usize],
    m_scalar: f64,
    need_matter: bool,
    sc: &mut OrderEvalScratch,
) -> Causal2OrderMetrics {
    eval_2order_bd_and_sj_inner(perm, m_scalar, need_matter, None, sc)
}

fn eval_2order_bd_and_sj_inner(
    perm: &[usize],
    m_scalar: f64,
    need_matter: bool,
    gr_hint: Option<(&[f64], usize, usize)>,
    sc: &mut OrderEvalScratch,
) -> Causal2OrderMetrics {
    let n = perm.len();
    if n == 0 || n > 128 || !m_scalar.is_finite() {
        let invalid = n > 128 || !m_scalar.is_finite();
        return Causal2OrderMetrics {
            s_bd: if invalid { f64::NAN } else { 0.0 },
            s_mat: if invalid { f64::NAN } else { 0.0 },
            n_rel: 0,
        };
    }
    if !need_matter {
        let (s_bd, n_rel, _) = eval_2order_bd_only(perm);
        return Causal2OrderMetrics { s_bd, s_mat: 0.0, n_rel };
    }

    let n2_len = n * n;
    if sc.gr.len() < n2_len {
        sc.gr.resize(n2_len, 0.0);
        sc.d_col.resize(n2_len, 0.0);
        sc.mat.resize(n2_len, 0.0);
    }
    let gr = &mut sc.gr[..n2_len];
    let d_col = &mut sc.d_col[..n2_len];
    let mat = &mut sc.mat[..n2_len];
    let c_mass = 0.5 * m_scalar * m_scalar;
    let valid_hint = gr_hint.filter(|&(prev, lo, hi)| prev.len() >= n2_len && lo < hi && hi < n);
    if c_mass != 0.0 && valid_hint.is_none() {
        gr.fill(0.0);
    }
    d_col.fill(0.0);

    let (s_bd, n_rel) = if n <= 64 {
        eval_2order_bd_and_sj_typed::<u64, 64>(perm, c_mass, valid_hint, gr, d_col)
    } else {
        eval_2order_bd_and_sj_typed::<u128, 128>(perm, c_mass, valid_hint, gr, d_col)
    };

    // Comprobar desbordamiento exponencial en G_R / Δ antes de formar M = I + Δ^T Δ
    let mut d_max = 0.0f64;
    for &v in d_col.iter() {
        let a = v.abs();
        if !a.is_finite() {
            return Causal2OrderMetrics { s_bd, s_mat: f64::NAN, n_rel };
        }
        if a > d_max {
            d_max = a;
        }
    }
    if d_max > 1e100 {
        return Causal2OrderMetrics { s_bd, s_mat: f64::NAN, n_rel };
    }

    // Helper SVD: ½ ln det(I + ΔᵀΔ) = ½ Σ ln(1 + σ_i(Δ)²) sin cuadrar κ(Δ).
    // Se usa cuando `d_max > 1e7` (donde `1.0 + d²` pierde precisión en f64) o como respaldo si Cholesky falla.
    let half_log_det_svd = |delta_col: &[f64], dim: usize| -> f64 {
        let (_, svals, _) = crate::linalg::svd_real_tall(delta_col, dim, dim);
        if svals.len() != dim || svals.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        let mut acc = 0.0f64;
        for &s in &svals {
            let sa = s.abs();
            if sa > 1e8 {
                let inv_s = 1.0 / sa;
                acc += sa.ln() + 0.5 * (inv_s * inv_s).ln_1p();
            } else {
                acc += 0.5 * (sa * sa).ln_1p();
            }
        }
        acc
    };

    if d_max > 1e7 {
        let log_det_half = half_log_det_svd(d_col, n);
        return Causal2OrderMetrics { s_bd, s_mat: log_det_half, n_rel };
    }

    // M = I + Δ^T Δ (triángulo inferior) acotando cada columna a su rango activo no nulo [lo..hi)
    let mut nz_lo = [0usize; 128];
    let mut nz_hi = [0usize; 128];
    for i in 0..n {
        let ci = &d_col[(i * n)..((i + 1) * n)];
        let lo = ci.iter().position(|&v| v != 0.0).unwrap_or(n);
        let hi = if lo < n {
            ci.iter().rposition(|&v| v != 0.0).map_or(lo, |p| p + 1)
        } else {
            lo
        };
        nz_lo[i] = lo;
        nz_hi[i] = hi;
    }
    for i in 0..n {
        let ci = &d_col[(i * n)..((i + 1) * n)];
        let lo_i = nz_lo[i];
        let hi_i = nz_hi[i];
        for j in 0..=i {
            let cj = &d_col[(j * n)..((j + 1) * n)];
            let lo = lo_i.max(nz_lo[j]);
            let hi = hi_i.min(nz_hi[j]);
            let mut sum = if i == j { 1.0 } else { 0.0 };
            if lo < hi {
                for (&a, &b) in ci[lo..hi].iter().zip(&cj[lo..hi]) {
                    sum += a * b;
                }
            }
            if !sum.is_finite() {
                let log_det_half = half_log_det_svd(d_col, n);
                return Causal2OrderMetrics { s_bd, s_mat: log_det_half, n_rel };
            }
            mat[i * n + j] = sum;
        }
    }
    let mut log_det_half = crate::linalg::cholesky_half_log_det_lower(mat, n);
    if !log_det_half.is_finite() {
        log_det_half = half_log_det_svd(d_col, n);
    }
    Causal2OrderMetrics { s_bd, s_mat: log_det_half, n_rel }
}

fn eval_2order_fast_scratch(
    perm: &[usize],
    m_scalar: f64,
    need_matter: bool,
    sc: &mut OrderEvalScratch,
) -> (f64, f64, usize) {
    let m = eval_2order_bd_and_sj(perm, m_scalar, need_matter, sc);
    (m.s_bd, m.s_mat, m.n_rel)
}

fn eval_2order_fast_swap(
    perm: &[usize],
    m_scalar: f64,
    need_matter: bool,
    gr_hint: Option<(&[f64], usize, usize)>,
    sc: &mut OrderEvalScratch,
) -> (f64, f64, usize) {
    let m = eval_2order_bd_and_sj_inner(perm, m_scalar, need_matter, gr_hint, sc);
    (m.s_bd, m.s_mat, m.n_rel)
}

/// Precalcula las máscaras de adyacencia no dirigida de enlaces causales (N₁) para un 2-orden fijo `perm`,
/// permitiendo giros locales de espines de Ising en O(deg) con `ΔE = 2 · s_i · Σ_{j ~ i} s_j`.
fn build_link_adj(perm: &[usize]) -> [u128; 128] {
    let n = perm.len();
    if n == 0 || n > 128 {
        return [0u128; 128];
    }
    let mut fut = [0u128; 128];
    let mut past = [0u128; 128];
    for i in 0..n {
        let pi = perm[i];
        let mut fi = 0u128;
        for (j, &pj) in perm.iter().enumerate().skip(i + 1) {
            if pi < pj {
                fi |= 1u128 << j;
                past[j] |= 1u128 << i;
            }
        }
        fut[i] = fi;
    }
    let mut adj = [0u128; 128];
    for i in 0..n {
        let mut mask = fut[i];
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if (fut[i] & past[j]) == 0 {
                adj[i] |= 1u128 << j;
                adj[j] |= 1u128 << i;
            }
        }
    }
    adj
}

/// Realiza `n / 2` intentos de giro de espines de Ising a orden causal fijo en O(deg) por giro,
/// reutilizando la máscara de adyacencia `adj_slot` mientras el orden `perm` no cambie.
fn ising_spin_sweep_fixed_order(
    perm: &[usize],
    adj_slot: &mut Option<[u128; 128]>,
    spins: &mut [i8],
    m_cur: &mut f64,
    j_ising: f64,
    rng: &mut SplitMix64,
) {
    let n = perm.len();
    if n == 0 {
        return;
    }
    let adj = adj_slot.get_or_insert_with(|| build_link_adj(perm));
    for _ in 0..(n / 2) {
        let idx = rng.next_usize_bounded(n);
        let si = spins[idx] as i64;
        let mut nb_sum = 0i64;
        let mut mask = adj[idx];
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            nb_sum += spins[j] as i64;
        }
        // E = −Σ_{links} s_i s_j  ⇒  al invertir s_idx → −s_idx, ΔE = +2 · s_idx · Σ_{j ~ idx} s_j
        let delta_e = (2 * si * nb_sum) as f64;
        let dw = -j_ising * delta_e;
        if dw >= 0.0 || rng.next_f64() < dw.exp() {
            spins[idx] = -spins[idx];
            *m_cur += delta_e;
        }
    }
}

/// Evalúa S_BD, número de relaciones y energía de Ising sobre enlaces causales (N₁) para el control
/// de materia clásica de Ising (benchmark estilo Glaser–Surya).
fn eval_2order_with_ising(perm: &[usize], spins: &[i8]) -> (f64, f64, usize) {
    let n = perm.len();
    if n == 0 || n > 128 || spins.len() < n {
        return (f64::NAN, f64::NAN, 0);
    }
    if n <= 64 {
        eval_2order_ising_typed::<u64, 64>(perm, spins)
    } else {
        eval_2order_ising_typed::<u128, 128>(perm, spins)
    }
}

/// Resultado de un punto de la escalera de *Parallel Tempering* (1 réplica β_m).
#[derive(Clone, Debug)]
pub struct PtReplicaResult {
    pub beta: f64,
    pub s_mean: f64,
    pub s_err: f64,
    pub dmm_mean: f64,
    pub dmm_err: f64,
    pub chi_s: f64,
    pub cv: f64,
    pub binder: f64,
    pub tau_int: f64,
    pub mat_mean: f64,
}

/// Resultado de una corrida completa de *Parallel Tempering* para un (N, modo de materia).
#[derive(Clone, Debug)]
pub struct PtRunResult {
    pub n_elem: usize,
    pub matter_mode: i32, // 0 = gravedad pura, 1 = SJ N_f=1, 2 = SJ N_f=2, -1 = Ising J=0,45
    pub swap_acceptance: f64,
    pub min_pair_swap: f64,
    pub beta_c_est: f64,
    pub chi_peak: f64,
    pub beta_c_main: f64,
    pub chi_peak_main: f64,
    pub binder_min_main: f64,
    pub beta_zero_idx: usize,
    pub replicas: Vec<PtReplicaResult>,
    /// Número explícito de errores de E/S o corrupción de checkpoint detectados en esta corrida (B-3).
    pub checkpoint_io_errors: usize,
}

/// Corre *Parallel Tempering* sobre `betas` con balance detallado exacto de intercambio de réplicas:
///   - `matter_mode == 0`: gravedad pura (N_f = 0)
///   - `matter_mode == 1, 2`: materia cuántica de Sorkin–Johnston con N_f = 1, 2 (m = 0,8)
///   - `matter_mode == -1`: materia clásica de Ising sobre enlaces causales (J_Ising = 0,45)
pub fn run_parallel_tempering_2d(
    n_elem: usize,
    betas: &[f64],
    sweeps: usize,
    matter_mode: i32,
    seed: u64,
) -> PtRunResult {
    let n = n_elem.clamp(12, 96);
    #[cfg(target_arch = "wasm32")]
    let sweeps = sweeps.clamp(1, 50_000);
    #[cfg(not(target_arch = "wasm32"))]
    let sweeps = sweeps.clamp(1, 1_000_000);
    let betas: Vec<f64> = betas.iter().take(64).map(|&b| clamp_finite(b, -10.0, 10.0, 0.0)).collect();
    if betas.is_empty() {
        return PtRunResult {
            n_elem: n,
            matter_mode,
            swap_acceptance: 0.0,
            min_pair_swap: 0.0,
            beta_c_est: 0.0,
            chi_peak: 0.0,
            beta_c_main: 0.0,
            chi_peak_main: 0.0,
            binder_min_main: 0.0,
            beta_zero_idx: 0,
            replicas: Vec::new(),
            checkpoint_io_errors: 0,
        };
    }
    let m_rep = betas.len();
    let therm = sweeps / 3;
    let m_scalar = 0.8f64;
    let nf = if matter_mode > 0 { matter_mode as f64 } else { 0.0 };
    let is_ising = matter_mode < 0;
    let j_ising = 0.45f64;
    let pairs_tot = (n * (n - 1)) as f64;
    let mut sc = OrderEvalScratch::new(n, matter_mode > 0);

    let mut rng = SplitMix64::new(seed ^ ((n as u64) << 24) ^ ((matter_mode as u64).wrapping_mul(0x9E37_79B9)));
    let mut perms: Vec<Vec<usize>> = Vec::with_capacity(m_rep);
    let mut spins: Vec<Vec<i8>> = Vec::with_capacity(m_rep);
    let mut gr_cache: Vec<Vec<f64>> = if matter_mode > 0 { Vec::with_capacity(m_rep) } else { Vec::new() };
    let mut s_cur = vec![0.0; m_rep];
    let mut m_cur = vec![0.0; m_rep];
    let mut r_cur = vec![0usize; m_rep];

    for r in 0..m_rep {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize_bounded(i + 1);
            p.swap(i, j);
        }
        let sp: Vec<i8> = (0..n).map(|_| if (rng.next_u64() & 1) == 0 { 1 } else { -1 }).collect();
        let (sb, mt, nr) = if is_ising {
            eval_2order_with_ising(&p, &sp)
        } else {
            eval_2order_fast_scratch(&p, m_scalar, matter_mode > 0, &mut sc)
        };
        if !(sb.is_finite() && mt.is_finite()) {
            return pt_nan_result(n, matter_mode, 0, 0);
        }
        perms.push(p);
        spins.push(sp);
        if matter_mode > 0 {
            gr_cache.push(sc.gr[..n * n].to_vec());
        }
        s_cur[r] = sb;
        m_cur[r] = mt;
        r_cur[r] = nr;
    }

    let mut ens = PtEnsemble {
        perms,
        spins,
        adj_cache: if is_ising { vec![None; m_rep] } else { Vec::new() },
        gr_cache,
        s_cur,
        m_cur,
        r_cur,
    };
    let sweep_params = PtSweepParams {
        n,
        m_rep,
        matter_mode,
        m_scalar,
        nf,
        j_ising,
        moves_per_sweep: (n / 2).max(6),
    };
    let n_meas = sweeps - therm;
    let mut s_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut d_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut m_sum = vec![0.0f64; m_rep];
    let mut pair_tries = vec![0usize; m_rep.saturating_sub(1)];
    let mut pair_accs = vec![0usize; m_rep.saturating_sub(1)];

    for sw in 0..sweeps {
        if !pt_sweep_once(
            sw,
            &sweep_params,
            &betas,
            &mut ens,
            &mut pair_tries,
            &mut pair_accs,
            &mut sc,
            &mut rng,
        ) {
            return pt_nan_result(n, matter_mode, 0, 0);
        }
        if sw >= therm {
            for r in 0..m_rep {
                s_hist[r].push(ens.s_cur[r]);
                d_hist[r].push(mm_dim_2d(2.0 * ens.r_cur[r] as f64 / pairs_tot));
                m_sum[r] += ens.m_cur[r] / n as f64;
            }
        }
    }

    pt_summarize_run(PtSummaryInput {
        n,
        matter_mode,
        betas: &betas,
        fixed_zero_idx: None,
        s_hist: &s_hist,
        d_hist: &d_hist,
        m_sum: &m_sum,
        pair_tries: &pair_tries,
        pair_accs: &pair_accs,
        seed,
    })
}

/// Escalera optimizada de 12 temperaturas β que muestrea densamente la ventana crítica β ∈ [0; 0,50].
pub const VIA_B_BETAS: [f64; 12] = [-0.25, -0.10, 0.00, 0.06, 0.12, 0.18, 0.25, 0.34, 0.46, 0.65, 0.95, 1.35];

/// Escalera refinada de 20 réplicas β (Fase 19) concentrada en la transición de Surya β ∈ [0; 0,35]
/// para mantener alta tasa de intercambio incluso en N = 48–64 (índice 4 fijado en β = 0,00).
pub const VIA_B_BETAS_20: [f64; 20] = [
    -0.25, -0.17, -0.10, -0.05, 0.00, 0.03, 0.06, 0.09, 0.12, 0.15,
    0.18, 0.22, 0.27, 0.33, 0.41, 0.52, 0.66, 0.84, 1.08, 1.35,
];

/// Redistribuye los nodos interiores de un subintervalo [b[lo], b[hi]] para igualar las tasas de
/// intercambio locales p_r (estrategia adaptativa de Katzgraber–Trebst), manteniendo extremos fijos.
/// Como −ln(p_r) ∝ Δβ_r · ΔE_r ya integra el salto de energía en cada intervalo, redistribuir
/// uniformemente en la resistencia acumulada (−ln p_r)^0,75 concentra réplicas justo sobre la
/// transición de primer orden de Surya (evitando cuellos de botella de intercambio).
fn adapt_beta_segment(betas: &mut [f64], pair_acc: &[f64], lo: usize, hi: usize) {
    if hi <= lo + 1 {
        return;
    }
    let m = hi - lo;
    let mut cum = vec![0.0; m + 1];
    for k in 0..m {
        let r = lo + k;
        let p = pair_acc[r].clamp(0.01, 0.98);
        let resist = (-p.ln()).powf(0.75) + 0.15;
        cum[k + 1] = cum[k] + resist;
    }
    let tot = cum[m];
    if tot <= 1e-12 {
        return;
    }
    let old = betas[lo..=hi].to_vec();
    for k in 1..m {
        let target = tot * (k as f64) / (m as f64);
        let mut seg = 0usize;
        while seg + 1 < m && cum[seg + 1] < target {
            seg += 1;
        }
        let frac = ((target - cum[seg]) / (cum[seg + 1] - cum[seg]).max(1e-12)).clamp(0.0, 1.0);
        let b_new = old[seg] + frac * (old[seg + 1] - old[seg]);
        // Mezcla amortiguada (50 % nueva, 50 % previa) para estabilidad suave
        betas[lo + k] = 0.5 * old[k] + 0.5 * b_new;
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use crate::via_b_checkpoint_json::{pt_checkpoint_io_error_count, reset_pt_checkpoint_io_error_count};
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use crate::via_b_checkpoint_json::parse_pt_checkpoint_json;
#[cfg(not(target_arch = "wasm32"))]
use crate::via_b_checkpoint_json::{
    load_pt_checkpoint_states, record_pt_checkpoint_io_error, save_pt_checkpoint, CkptLoadOutcome, PtCheckpointMeta,
};

/// Fase 19 (Vía B): *Parallel Tempering* con escalera adaptativa de 20 réplicas (Katzgraber–Trebst)
/// fijando β = 0 en `zero_idx`. Determinista por defecto (guarda checkpoint si `ckpt_tag` es `Some`,
/// pero NO reanuda automáticamente a menos que se invoque `run_parallel_tempering_adaptive_ex(..., true)`).
pub fn run_parallel_tempering_adaptive(
    n_elem: usize,
    base_betas: &[f64],
    zero_idx: usize,
    sweeps: usize,
    matter_mode: i32,
    seed: u64,
    ckpt_tag: Option<&str>,
) -> PtRunResult {
    run_parallel_tempering_adaptive_ex(PtAdaptiveConfig {
        n_elem,
        base_betas,
        zero_idx,
        sweeps,
        matter_mode,
        seed,
        ckpt_tag,
        resume: false,
    })
}

/// Parámetros de configuración para `run_parallel_tempering_adaptive_ex`.
#[derive(Clone, Copy)]
pub struct PtAdaptiveConfig<'a> {
    pub n_elem: usize,
    pub base_betas: &'a [f64],
    pub zero_idx: usize,
    pub sweeps: usize,
    pub matter_mode: i32,
    pub seed: u64,
    pub ckpt_tag: Option<&'a str>,
    pub resume: bool,
}

/// Estado mutable de las réplicas durante un barrido de Parallel Tempering.
struct PtEnsemble {
    perms: Vec<Vec<usize>>,
    spins: Vec<Vec<i8>>,
    adj_cache: Vec<Option<[u128; 128]>>,
    gr_cache: Vec<Vec<f64>>,
    s_cur: Vec<f64>,
    m_cur: Vec<f64>,
    r_cur: Vec<usize>,
}

/// Parámetros invariantes por barrido de Parallel Tempering (compartidos por modo fijo y adaptativo).
struct PtSweepParams {
    n: usize,
    m_rep: usize,
    matter_mode: i32,
    m_scalar: f64,
    nf: f64,
    j_ising: f64,
    moves_per_sweep: usize,
}

/// Construye un `PtRunResult` fallido (campos escalares en `NaN` y sin réplicas) cuando
/// una evaluación de acción/materia resulta no finita.
pub(crate) fn pt_nan_result(
    n_elem: usize,
    matter_mode: i32,
    beta_zero_idx: usize,
    checkpoint_io_errors: usize,
) -> PtRunResult {
    PtRunResult {
        n_elem,
        matter_mode,
        swap_acceptance: f64::NAN,
        min_pair_swap: f64::NAN,
        beta_c_est: f64::NAN,
        chi_peak: f64::NAN,
        beta_c_main: f64::NAN,
        chi_peak_main: f64::NAN,
        binder_min_main: f64::NAN,
        beta_zero_idx,
        replicas: Vec::new(),
        checkpoint_io_errors,
    }
}

/// Ejecuta un barrido completo de Parallel Tempering: movimientos locales de Metropolis + espines Ising
/// (si `matter_mode < 0`) + intercambios par/impar entre réplicas adyacentes con balance detallado exacto.
/// Devuelve `false` si cualquier evaluación propuesta produce un valor no finito (`NaN`/`Inf`).
#[allow(clippy::too_many_arguments)]
fn pt_sweep_once(
    sw: usize,
    params: &PtSweepParams,
    betas_ref: &[f64],
    ens: &mut PtEnsemble,
    pair_tries: &mut [usize],
    pair_accs: &mut [usize],
    sc: &mut OrderEvalScratch,
    rng: &mut SplitMix64,
) -> bool {
    let is_ising = params.matter_mode < 0;
    let need_sj = params.matter_mode > 0;
    for (r, &beta) in betas_ref.iter().enumerate().take(params.m_rep) {
        for _ in 0..params.moves_per_sweep {
            let a = rng.next_usize_bounded(params.n);
            let mut b = rng.next_usize_bounded(params.n - 1);
            if b >= a {
                b += 1;
            }
            ens.perms[r].swap(a, b);
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let (sn, mn, rn) = if is_ising {
                eval_2order_with_ising(&ens.perms[r], &ens.spins[r])
            } else {
                let gr_hint = if need_sj && r < ens.gr_cache.len() {
                    Some((ens.gr_cache[r].as_slice(), lo, hi))
                } else {
                    None
                };
                eval_2order_fast_swap(&ens.perms[r], params.m_scalar, need_sj, gr_hint, sc)
            };
            if !(sn.is_finite() && mn.is_finite()) {
                ens.perms[r].swap(a, b);
                return false;
            }
            let dw = if is_ising {
                beta * (sn - ens.s_cur[r]) - params.j_ising * (mn - ens.m_cur[r])
            } else {
                beta * (sn - ens.s_cur[r]) - params.nf * (mn - ens.m_cur[r])
            };
            if !dw.is_finite() {
                ens.perms[r].swap(a, b);
                return false;
            }
            if dw >= 0.0 || rng.next_f64() < dw.exp() {
                ens.s_cur[r] = sn;
                ens.m_cur[r] = mn;
                ens.r_cur[r] = rn;
                if need_sj && r < ens.gr_cache.len() {
                    std::mem::swap(&mut ens.gr_cache[r], &mut sc.gr);
                }
                if is_ising {
                    ens.adj_cache[r] = None;
                }
            } else {
                ens.perms[r].swap(a, b);
            }
        }
        if is_ising {
            ising_spin_sweep_fixed_order(
                &ens.perms[r],
                &mut ens.adj_cache[r],
                &mut ens.spins[r],
                &mut ens.m_cur[r],
                params.j_ising,
                rng,
            );
            if !ens.m_cur[r].is_finite() {
                return false;
            }
        }
    }
    let mut r = sw % 2;
    while r + 1 < params.m_rep {
        let dw = (betas_ref[r + 1] - betas_ref[r]) * (ens.s_cur[r] - ens.s_cur[r + 1]);
        if !dw.is_finite() {
            return false;
        }
        pair_tries[r] += 1;
        if dw >= 0.0 || rng.next_f64() < dw.exp() {
            ens.perms.swap(r, r + 1);
            ens.spins.swap(r, r + 1);
            if is_ising {
                ens.adj_cache.swap(r, r + 1);
            }
            if need_sj && r + 1 < ens.gr_cache.len() {
                ens.gr_cache.swap(r, r + 1);
            }
            ens.s_cur.swap(r, r + 1);
            ens.m_cur.swap(r, r + 1);
            ens.r_cur.swap(r, r + 1);
            pair_accs[r] += 1;
        }
        r += 2;
    }
    true
}

/// Entradas para resumir series de Parallel Tempering (autocorrelación, block bootstrap, χ_S, C_V y Binder).
struct PtSummaryInput<'a> {
    n: usize,
    matter_mode: i32,
    betas: &'a [f64],
    fixed_zero_idx: Option<usize>,
    s_hist: &'a [Vec<f64>],
    d_hist: &'a [Vec<f64>],
    m_sum: &'a [f64],
    pair_tries: &'a [usize],
    pair_accs: &'a [usize],
    seed: u64,
}

/// Longitud de bloque adaptativa para *moving-block bootstrap* basada en `2·τ_int`,
/// acotada dinámicamente a `(series_len / 5).max(2)` (al menos ~5 bloques independientes).
/// Devuelve `None` si `tau` no es finito para propagar `NaN` explícitamente en lugar de caer en `blk = 2`.
#[inline]
pub(crate) fn adaptive_bootstrap_block_len(series_len: usize, tau: f64) -> Option<usize> {
    if !tau.is_finite() {
        return None;
    }
    let max_blk = (series_len / 5).max(2);
    let raw = (2.0 * tau.max(0.5)).ceil();
    let blk = if raw >= max_blk as f64 { max_blk } else { (raw as usize).max(2) };
    Some(blk)
}

fn pt_summarize_run(inp: PtSummaryInput<'_>) -> PtRunResult {
    let m_rep = inp.betas.len();
    let inv_n = 1.0 / inp.n.max(1) as f64;
    let mut replicas = Vec::with_capacity(m_rep);
    let (mut best_chi, mut best_beta_c) = (f64::NEG_INFINITY, f64::NAN);
    let (mut best_chi_main, mut best_beta_c_main) = (f64::NEG_INFINITY, f64::NAN);
    let mut binder_min_main = f64::INFINITY;
    let mut any_chi_nan = false;
    let mut any_chi_main_nan = false;
    let mut any_binder_main_nan = false;
    let mut beta_zero_idx = inp.fixed_zero_idx.unwrap_or(0);
    let mut best_zero_dist = f64::INFINITY;
    for r in 0..m_rep {
        let tau_s = integrated_autocorr_time(&inp.s_hist[r]);
        let (sm_raw, se_raw) = match adaptive_bootstrap_block_len(inp.s_hist[r].len(), tau_s) {
            Some(blk_s) => block_bootstrap_mean_err(&inp.s_hist[r], blk_s, 160, inp.seed ^ (r as u64 * 131)),
            None => (f64::NAN, f64::NAN),
        };
        let (sm, se) = (sm_raw * inv_n, se_raw * inv_n);
        let tau_d = integrated_autocorr_time(&inp.d_hist[r]);
        let (dm, de) = match adaptive_bootstrap_block_len(inp.d_hist[r].len(), tau_d) {
            Some(blk_d) => block_bootstrap_mean_err(&inp.d_hist[r], blk_d, 160, inp.seed ^ (r as u64 * 997)),
            None => (f64::NAN, f64::NAN),
        };
        let tau = tau_s;
        let (chi, cv, binder) = susceptibility_cv_binder(&inp.s_hist[r], inp.betas[r], inp.n);
        let mm = inp.m_sum[r] / inp.s_hist[r].len().max(1) as f64;
        if inp.fixed_zero_idx.is_none() && inp.betas[r].abs() < best_zero_dist {
            best_zero_dist = inp.betas[r].abs();
            beta_zero_idx = r;
        }
        if inp.betas[r] >= 0.0 {
            if !chi.is_finite() {
                any_chi_nan = true;
            } else if chi > best_chi {
                best_chi = chi;
                best_beta_c = inp.betas[r];
            }
        }
        if inp.betas[r] >= 0.0 && inp.betas[r] <= 0.35 {
            if !chi.is_finite() {
                any_chi_main_nan = true;
            } else if chi > best_chi_main {
                best_chi_main = chi;
                best_beta_c_main = inp.betas[r];
            }
            if !binder.is_finite() {
                any_binder_main_nan = true;
            } else if binder < binder_min_main {
                binder_min_main = binder;
            }
        }
        replicas.push(PtReplicaResult {
            beta: inp.betas[r],
            s_mean: sm,
            s_err: se,
            dmm_mean: dm,
            dmm_err: de,
            chi_s: chi,
            cv,
            binder,
            tau_int: tau,
            mat_mean: mm,
        });
    }
    let tot_acc: usize = inp.pair_accs.iter().sum();
    let tot_try: usize = inp.pair_tries.iter().sum();
    let min_pair_swap = if inp.pair_accs.is_empty() || inp.pair_tries.is_empty() {
        0.0
    } else {
        inp.pair_accs
            .iter()
            .zip(inp.pair_tries)
            .map(|(&a, &t)| a as f64 / t.max(1) as f64)
            .fold(1.0f64, f64::min)
    };

    PtRunResult {
        n_elem: inp.n,
        matter_mode: inp.matter_mode,
        swap_acceptance: tot_acc as f64 / tot_try.max(1) as f64,
        min_pair_swap,
        beta_c_est: if !any_chi_nan && best_chi.is_finite() { best_beta_c } else { f64::NAN },
        chi_peak: if !any_chi_nan && best_chi.is_finite() { best_chi } else { f64::NAN },
        beta_c_main: if !any_chi_main_nan && best_chi_main.is_finite() { best_beta_c_main } else { f64::NAN },
        chi_peak_main: if !any_chi_main_nan && best_chi_main.is_finite() { best_chi_main } else { f64::NAN },
        binder_min_main: if !any_binder_main_nan && binder_min_main.is_finite() { binder_min_main } else { f64::NAN },
        beta_zero_idx,
        replicas,
        checkpoint_io_errors: 0,
    }
}

/// Inicializa `m_rep` permutaciones aleatorias (Fisher-Yates sin sesgo) y configuraciones de espín ±1.
fn init_random_replicas(m_rep: usize, n: usize, rng: &mut SplitMix64) -> (Vec<Vec<usize>>, Vec<Vec<i8>>) {
    let mut ps = Vec::with_capacity(m_rep);
    let mut ss = Vec::with_capacity(m_rep);
    for _ in 0..m_rep {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize_bounded(i + 1);
            p.swap(i, j);
        }
        let sp: Vec<i8> = (0..n).map(|_| if (rng.next_u64() & 1) == 0 { 1 } else { -1 }).collect();
        ps.push(p);
        ss.push(sp);
    }
    (ps, ss)
}

/// Versión extendida de `run_parallel_tempering_adaptive` con reanudación explícita (`resume: bool`)
/// desde `datos_investigacion/checkpoints/<tag>.json`.
pub fn run_parallel_tempering_adaptive_ex(cfg: PtAdaptiveConfig<'_>) -> PtRunResult {
    run_parallel_tempering_adaptive_impl(cfg, cfg.ckpt_tag.is_some())
}

fn run_parallel_tempering_adaptive_impl(cfg: PtAdaptiveConfig<'_>, save_ckpt: bool) -> PtRunResult {
    let PtAdaptiveConfig { n_elem, base_betas, zero_idx: zero_idx_hint, sweeps, matter_mode, seed, ckpt_tag, resume } = cfg;
    let n = n_elem.clamp(12, 96);
    #[cfg(target_arch = "wasm32")]
    let sweeps = sweeps.clamp(1, 50_000);
    #[cfg(not(target_arch = "wasm32"))]
    let sweeps = sweeps.clamp(1, 1_000_000);
    let mut sanitized_base: Vec<f64> = if base_betas.len() >= 2 {
        base_betas.iter().take(64).map(|&b| clamp_finite(b, -10.0, 10.0, 0.0)).collect()
    } else {
        VIA_B_BETAS_20.to_vec()
    };
    sanitized_base.sort_by(f64::total_cmp);
    // Garantizar separación estricta `w[1] - w[0] > 1e-12` alineada con `parse_pt_checkpoint_json`.
    let mut dedup_betas: Vec<f64> = Vec::with_capacity(sanitized_base.len());
    for b in sanitized_base {
        if dedup_betas.last().is_none_or(|&prev| b - prev > 1e-12) {
            dedup_betas.push(b);
        }
    }
    let mut betas = if dedup_betas.len() >= 2 { dedup_betas } else { VIA_B_BETAS_20.to_vec() };
    let m_rep = betas.len();
    let m_scalar = 0.8f64;
    let nf = if matter_mode > 0 { matter_mode as f64 } else { 0.0 };
    let is_ising = matter_mode < 0;
    let j_ising = 0.45f64;
    let pairs_tot = (n * (n - 1)) as f64;
    let mut sc = OrderEvalScratch::new(n, matter_mode > 0);
    let mut rng = SplitMix64::new(seed ^ ((n as u64) << 24) ^ ((matter_mode as u64).wrapping_mul(0x9E37_79B9)));

    #[cfg(not(target_arch = "wasm32"))]
    let mut resumed = false;
    #[cfg(not(target_arch = "wasm32"))]
    let mut preserve_corrupt_ckpt = false;
    #[cfg(not(target_arch = "wasm32"))]
    let mut ckpt_io_errors = 0usize;
    #[cfg(target_arch = "wasm32")]
    let resumed = false;
    #[cfg(target_arch = "wasm32")]
    let ckpt_io_errors = 0usize;
    let (perms, spins) = {
        #[cfg(not(target_arch = "wasm32"))]
        let state_pair = {
            let outcome = if resume {
                if let Some(tag) = ckpt_tag {
                    load_pt_checkpoint_states(tag, n, matter_mode, m_rep)
                } else {
                    CkptLoadOutcome::NotFound
                }
            } else {
                CkptLoadOutcome::NotFound
            };
            match outcome {
                CkptLoadOutcome::Loaded(ck) => {
                    let expected_lo = betas[0];
                    let expected_hi = betas[m_rep - 1];
                    let expected_has_zero = betas.iter().any(|b| b.abs() < 1e-12);
                    let loaded_has_zero = ck.betas.iter().any(|b| b.abs() < 1e-12);
                    let endpoints_ok = ck.betas.len() == m_rep
                        && (ck.betas[0] - expected_lo).abs() <= 1e-6
                        && (ck.betas[m_rep - 1] - expected_hi).abs() <= 1e-6;
                    if !endpoints_ok || (expected_has_zero && !loaded_has_zero) {
                        eprintln!(
                            "[via_b] ADVERTENCIA: --resume rechazó checkpoint '{}' (escalera betas incompatible con extremos [{:.4}, {:.4}] o sin β=0); se conserva sin sobrescribir y se inicia corrida fresca.",
                            ckpt_tag.unwrap_or(""),
                            expected_lo,
                            expected_hi
                        );
                        record_pt_checkpoint_io_error();
                        ckpt_io_errors += 1;
                        preserve_corrupt_ckpt = true;
                        init_random_replicas(m_rep, n, &mut rng)
                    } else {
                        betas = ck.betas.into_iter().map(|b| clamp_finite(b, -10.0, 10.0, 0.0)).collect();
                        if let Some(rs) = ck.rng_seed {
                            rng = SplitMix64::from_state(rs);
                        } else {
                            // Checkpoint heredado sin `rng_seed`: derivar una semilla determinista del estado
                            // reanudado para evitar repetir exactamente la secuencia PRNG del sweep 0.
                            let mut h = rng.state() ^ 0xA5A5_5A5A_D1B5_4A32;
                            for p in &ck.perms {
                                for &v in p {
                                    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(v as u64 + 1);
                                }
                            }
                            for sp in &ck.spins {
                                for &s in sp {
                                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add((s as i64 + 2) as u64);
                                }
                            }
                            rng = SplitMix64::new(h);
                        }
                        resumed = true;
                        (ck.perms, ck.spins)
                    }
                }
                CkptLoadOutcome::Corrupt(reason) => {
                    eprintln!(
                        "[via_b] ADVERTENCIA: --resume falló en checkpoint '{}' ({}); se conserva sin sobrescribir y se inicia corrida fresca.",
                        ckpt_tag.unwrap_or(""),
                        reason
                    );
                    record_pt_checkpoint_io_error();
                    ckpt_io_errors += 1;
                    preserve_corrupt_ckpt = true;
                    init_random_replicas(m_rep, n, &mut rng)
                }
                CkptLoadOutcome::NotFound => init_random_replicas(m_rep, n, &mut rng),
            }
        };
        #[cfg(target_arch = "wasm32")]
        let state_pair = {
            let _ = resume;
            init_random_replicas(m_rep, n, &mut rng)
        };
        state_pair
    };
    let zero_idx = if zero_idx_hint < betas.len() && betas[zero_idx_hint].abs() < 1e-12 {
        zero_idx_hint
    } else {
        betas
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    let mut s_cur = vec![0.0; m_rep];
    let mut m_cur = vec![0.0; m_rep];
    let mut r_cur = vec![0usize; m_rep];
    let mut gr_cache: Vec<Vec<f64>> = if matter_mode > 0 { Vec::with_capacity(m_rep) } else { Vec::new() };
    for r in 0..m_rep {
        let (sb, mt, nr) = if is_ising {
            eval_2order_with_ising(&perms[r], &spins[r])
        } else {
            eval_2order_fast_scratch(&perms[r], m_scalar, matter_mode > 0, &mut sc)
        };
        if !(sb.is_finite() && mt.is_finite()) {
            return pt_nan_result(n, matter_mode, zero_idx, ckpt_io_errors);
        }
        if matter_mode > 0 {
            gr_cache.push(sc.gr[..n * n].to_vec());
        }
        s_cur[r] = sb;
        m_cur[r] = mt;
        r_cur[r] = nr;
    }

    let mut ens = PtEnsemble {
        perms,
        spins,
        adj_cache: if is_ising { vec![None; m_rep] } else { Vec::new() },
        gr_cache,
        s_cur,
        m_cur,
        r_cur,
    };
    let sweep_params = PtSweepParams {
        n,
        m_rep,
        matter_mode,
        m_scalar,
        nf,
        j_ising,
        moves_per_sweep: (n / 2).max(6),
    };

    // Fase 1: calentamiento y ajuste adaptativo de la escalera β (2 rondas iterativas cuando N ≥ 48
    // para aliviar el cuello de botella de intercambio; si se reanuda desde checkpoint, se conservan los β).
    if !resumed {
        let adapt_rounds = if n >= 48 { 2usize } else { 1usize };
        let warmup = if adapt_rounds == 1 {
            (sweeps / 5).clamp(40, 220)
        } else {
            (sweeps / 8).clamp(35, 160)
        };
        for _round in 0..adapt_rounds {
            let mut w_tries = vec![0usize; m_rep - 1];
            let mut w_accs = vec![0usize; m_rep - 1];
            for sw in 0..warmup {
                if !pt_sweep_once(
                    sw,
                    &sweep_params,
                    &betas,
                    &mut ens,
                    &mut w_tries,
                    &mut w_accs,
                    &mut sc,
                    &mut rng,
                ) {
                    return pt_nan_result(n, matter_mode, zero_idx, ckpt_io_errors);
                }
            }
            let w_rates: Vec<f64> = w_accs.iter().zip(&w_tries).map(|(&a, &t)| a as f64 / t.max(1) as f64).collect();
            adapt_beta_segment(&mut betas, &w_rates, 0, zero_idx);
            adapt_beta_segment(&mut betas, &w_rates, zero_idx, m_rep - 1);
        }
    }

    // Fase 2: producción con escalera adaptada (termalización corta + mediciones)
    let therm = (sweeps / 4).max(30);
    let n_meas = sweeps.saturating_sub(therm).max(40);
    let mut s_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut d_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut m_sum = vec![0.0f64; m_rep];
    let mut pair_tries = vec![0usize; m_rep - 1];
    let mut pair_accs = vec![0usize; m_rep - 1];

    for sw in 0..(therm + n_meas) {
        if !pt_sweep_once(
            sw,
            &sweep_params,
            &betas,
            &mut ens,
            &mut pair_tries,
            &mut pair_accs,
            &mut sc,
            &mut rng,
        ) {
            return pt_nan_result(n, matter_mode, zero_idx, ckpt_io_errors);
        }
        if sw >= therm {
            for r in 0..m_rep {
                s_hist[r].push(ens.s_cur[r]);
                d_hist[r].push(mm_dim_2d(2.0 * ens.r_cur[r] as f64 / pairs_tot));
                m_sum[r] += ens.m_cur[r] / n as f64;
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
    let mut res = pt_summarize_run(PtSummaryInput {
        n,
        matter_mode,
        betas: &betas,
        fixed_zero_idx: Some(zero_idx),
        s_hist: &s_hist,
        d_hist: &d_hist,
        m_sum: &m_sum,
        pair_tries: &pair_tries,
        pair_accs: &pair_accs,
        seed,
    });

    #[cfg(not(target_arch = "wasm32"))]
    if save_ckpt && !preserve_corrupt_ckpt {
        if let Some(tag) = ckpt_tag {
            if !save_pt_checkpoint(
                PtCheckpointMeta { tag, n_elem: n, matter_mode, sweeps, rng_seed: rng.state() },
                &betas,
                &ens.perms,
                &ens.spins,
                &res,
            ) {
                ckpt_io_errors += 1;
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        res.checkpoint_io_errors = ckpt_io_errors;
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (ckpt_tag, save_ckpt);

    res
}

/// Ajuste de escalado de tamaño finito (FSS) por modelo de materia sobre múltiples tamaños N.
#[derive(Clone, Debug)]
pub struct FssModeFit {
    pub matter_mode: i32,
    pub gamma_chi: f64,      // exponente en χ_pico(N) ∝ N^γ (≈ 1 para transición de 1.er orden)
    pub r2_chi: f64,
    pub dmm_inf: f64,        // extrapolación 1/N de d_MM(β=0, N → ∞)
    pub dmm_slope: f64,      // pendiente b en d_MM(N) = d_∞ + b/N
    pub beta_c_inf: f64,     // extrapolación 1/N de β_c^main(N → ∞)
    pub min_swap_all_n: f64, // tasa de intercambio global mínima observada en el tamaño mayor
    pub binder_min_largest: f64,
}

/// Ejecuta la batería FSS completa con 20 réplicas adaptativas sobre los tamaños `sizes`
/// (con paralelismo acotado en nativo y checkpoints deterministas por defecto) y extrae los ajustes FSS.
pub fn run_via_b_fss_suite(sizes: &[usize], sweeps_per_size: &[usize], save_ckpt: bool) -> (Vec<PtRunResult>, Vec<FssModeFit>) {
    run_via_b_fss_suite_ex(sizes, sweeps_per_size, save_ckpt, false)
}

/// Valida rápidamente todos los checkpoints existentes de `via-b-fss` antes de lanzar la suite PT.
/// Devuelve la lista de errores detectados (corrupción o escalera β incompatible) para fallar
/// rápido en `--resume` en lugar de descartar la corrida completa al final.
#[cfg(not(target_arch = "wasm32"))]
pub fn validate_via_b_fss_checkpoints(sizes: &[usize]) -> Vec<String> {
    let modes = [0i32, 1, 2, -1];
    let m_rep = VIA_B_BETAS_20.len();
    let expected_lo = VIA_B_BETAS_20[0];
    let expected_hi = VIA_B_BETAS_20[m_rep - 1];
    let mut errs = Vec::new();
    let mut unique_sizes: Vec<usize> = sizes.iter().map(|&n| n.clamp(12, 96)).collect();
    unique_sizes.sort_unstable();
    unique_sizes.dedup();
    for n in unique_sizes {
        for &m in &modes {
            let tag = format!(
                "via_b_N{}_m{}",
                n,
                if m < 0 { "ising".to_string() } else { m.to_string() }
            );
            match load_pt_checkpoint_states(&tag, n, m, m_rep) {
                CkptLoadOutcome::NotFound => {}
                CkptLoadOutcome::Corrupt(reason) => {
                    errs.push(format!("checkpoint '{tag}' corrupto: {reason}"));
                }
                CkptLoadOutcome::Loaded(ck) => {
                    let loaded_has_zero = ck.betas.iter().any(|b| b.abs() < 1e-12);
                    let endpoints_ok = ck.betas.len() == m_rep
                        && (ck.betas[0] - expected_lo).abs() <= 1e-6
                        && (ck.betas[m_rep - 1] - expected_hi).abs() <= 1e-6;
                    if !endpoints_ok || !loaded_has_zero {
                        errs.push(format!(
                            "checkpoint '{tag}' incompatible con extremos [{expected_lo:.4}, {expected_hi:.4}] o sin β=0"
                        ));
                    }
                }
            }
        }
    }
    errs
}

/// Versión extendida de `run_via_b_fss_suite` con reanudación explícita (`resume: bool`).
pub fn run_via_b_fss_suite_ex(
    sizes: &[usize],
    sweeps_per_size: &[usize],
    save_ckpt: bool,
    resume: bool,
) -> (Vec<PtRunResult>, Vec<FssModeFit>) {
    let modes = [0i32, 1, 2, -1];
    // Clampar, ordenar y deduplicar tamaños para evitar colisiones de checkpoints en paralelo
    // y garantizar orden determinista creciente en N.
    let mut size_sweeps: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    for (si, &n_raw) in sizes.iter().enumerate() {
        let n_clamped = n_raw.clamp(12, 96);
        let sw = if sweeps_per_size.is_empty() {
            200
        } else {
            sweeps_per_size[si.min(sweeps_per_size.len() - 1)]
        };
        size_sweeps
            .entry(n_clamped)
            .and_modify(|prev| *prev = (*prev).max(sw))
            .or_insert(sw);
    }
    let mut tasks = Vec::with_capacity(size_sweeps.len() * modes.len());
    for (n_clamped, sw) in size_sweeps {
        for &m in &modes {
            tasks.push((tasks.len(), n_clamped, m, sw));
        }
    }

    // Regla LPT (Longest Processing Time first): encolar primero los N mayores y, a igual N, los
    // modos Sorkin–Johnston O(N³) (`m > 0`) antes que gravedad pura/Ising O(N²), preservando el orden final.
    let mut dispatch = tasks;
    dispatch.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| (b.2 > 0).cmp(&(a.2 > 0)))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut runs_with_idx: Vec<(usize, PtRunResult)> = par_map(&dispatch, |&(idx, n, m, sw)| {
        #[cfg(not(target_arch = "wasm32"))]
        let tag = if save_ckpt || resume {
            Some(format!("via_b_N{}_m{}", n, if m < 0 { "ising".to_string() } else { m.to_string() }))
        } else {
            None
        };
        #[cfg(target_arch = "wasm32")]
        let tag: Option<String> = {
            let _ = (save_ckpt, resume);
            None
        };
        (
            idx,
            run_parallel_tempering_adaptive_impl(
                PtAdaptiveConfig {
                    n_elem: n,
                    base_betas: &VIA_B_BETAS_20,
                    zero_idx: 4,
                    sweeps: sw,
                    matter_mode: m,
                    seed: 0x19B0_2026 ^ (idx as u64).wrapping_mul(104729),
                    ckpt_tag: tag.as_deref(),
                    resume,
                },
                save_ckpt,
            ),
        )
    });
    runs_with_idx.sort_by_key(|(idx, _)| *idx);
    let runs: Vec<PtRunResult> = runs_with_idx.into_iter().map(|(_, r)| r).collect();

    let mut fits = Vec::with_capacity(modes.len());
    for &m in &modes {
        let mruns: Vec<&PtRunResult> = runs.iter().filter(|r| r.matter_mode == m).collect();
        let ln_n: Vec<f64> = mruns.iter().map(|r| (r.n_elem as f64).ln()).collect();
        let ln_chi: Vec<f64> = mruns
            .iter()
            .map(|r| if r.chi_peak_main.is_finite() { r.chi_peak_main.max(1e-6).ln() } else { f64::NAN })
            .collect();
        let inv_n: Vec<f64> = mruns.iter().map(|r| 1.0 / r.n_elem as f64).collect();
        let dmms: Vec<f64> = mruns
            .iter()
            .map(|r| r.replicas.get(r.beta_zero_idx).map_or(f64::NAN, |rep| rep.dmm_mean))
            .collect();
        let bcs: Vec<f64> = mruns.iter().map(|r| r.beta_c_main).collect();
        let (_, gamma_chi, r2_chi) = lin_fit_r2(&ln_n, &ln_chi);
        let (dmm_inf, dmm_slope, _) = lin_fit_r2(&inv_n, &dmms);
        let (beta_c_inf, _, _) = lin_fit_r2(&inv_n, &bcs);
        let min_swap_all_n = mruns.iter().map(|r| r.swap_acceptance).fold(1.0f64, crate::util::min_propagating_nan);
        let binder_min_largest = mruns
            .iter()
            .max_by_key(|r| r.n_elem)
            .map(|r| r.binder_min_main)
            .unwrap_or(0.0);
        fits.push(FssModeFit {
            matter_mode: m,
            gamma_chi,
            r2_chi,
            dmm_inf,
            dmm_slope,
            beta_c_inf,
            min_swap_all_n,
            binder_min_largest,
        });
    }
    (runs, fits)
}

/// Empaqueta el resumen compacto FSS (sin indexación directa a `replicas` para tolerar
/// corridas fallidas con `replicas` vacío y propagar `NaN`).
pub(crate) fn pack_via_b_adaptive_fss(runs: &[PtRunResult], fits: &[FssModeFit]) -> Vec<f64> {
    // Salida:
    // Cabecera (2): [n_fits (4), n_runs (12)]
    // 4 × FssModeFit (8 floats): [mode, gamma_chi, r2_chi, dmm_inf, dmm_slope, beta_c_inf, min_swap, binder_min_largest]
    // 12 × RunSummary (8 floats): [N, mode, swap_acc, min_pair_swap, beta_c_main, chi_peak_main, dmm_b0, dmm_b0_err]
    let mut out = vec![fits.len() as f64, runs.len() as f64];
    for f in fits {
        out.extend_from_slice(&[
            f.matter_mode as f64,
            f.gamma_chi,
            f.r2_chi,
            f.dmm_inf,
            f.dmm_slope,
            f.beta_c_inf,
            f.min_swap_all_n,
            f.binder_min_largest,
        ]);
    }
    for r in runs {
        let (dmm_b0, dmm_b0_err) = r
            .replicas
            .get(r.beta_zero_idx)
            .map_or((f64::NAN, f64::NAN), |r0| (r0.dmm_mean, r0.dmm_err));
        out.extend_from_slice(&[
            r.n_elem as f64,
            r.matter_mode as f64,
            r.swap_acceptance,
            r.min_pair_swap,
            r.beta_c_main,
            r.chi_peak_main,
            dmm_b0,
            dmm_b0_err,
        ]);
    }
    out
}

/// Versión compacta para WASM / test de la Fase 19 (Vía B): 20 réplicas adaptativas sobre
/// N ∈ {16, 22, 28} × 4 modelos con ajuste explícito de tamaño finito (γ, d_∞, β_c(∞), swap_acc).
pub fn run_via_b_adaptive_fss_compact(sweeps: usize) -> Vec<f64> {
    let sw = sweeps.clamp(160, 600);
    let sizes = [16usize, 22, 28];
    let sws = [sw, sw, (sw * 4 / 5).max(150)];
    let (runs, fits) = run_via_b_fss_suite(&sizes, &sws, false);
    pack_via_b_adaptive_fss(&runs, &fits)
}

/// Ejecuta la **Vía B** completa (Parallel Tempering + escalado de tamaño finito + control Ising):
/// Compara gravedad pura (N_f = 0), Sorkin–Johnston (N_f = 1, 2) e Ising sobre enlaces en dos tamaños
/// (`n_small` y `n_large`, p. ej. 16 y 24 en WASM; 20, 28, 36 y 48 en `qsu_cli`).
pub fn run_via_b_causal_pt_scaling(n_small: usize, n_large: usize, sweeps: usize) -> Vec<f64> {
    let sizes = [n_small.clamp(14, 48), n_large.clamp(16, 64)];
    let modes = [0i32, 1, 2, -1]; // 0=puro, 1=SJ1, 2=SJ2, -1=Ising
    let mut tasks = Vec::with_capacity(sizes.len() * modes.len());
    for &n in &sizes {
        for &m in &modes {
            tasks.push((n, m));
        }
    }

    let indexed_tasks: Vec<(usize, (usize, i32))> = tasks.into_iter().enumerate().collect();
    let runs: Vec<PtRunResult> = par_map(&indexed_tasks, |&(idx, (n, m))| {
        run_parallel_tempering_2d(n, &VIA_B_BETAS, sweeps, m, 0x18B0_2026 ^ (idx as u64 * 7919))
    });

    // Formato de salida compacto:
    // Cabecera (3): [n_runs (8), n_betas (12), n_fields_per_rep (8)]
    // Por cada corrida (8): [n_elem, matter_mode, swap_acc, beta_c_est, chi_peak]
    //   seguido de n_betas × [beta, s_mean, s_err, dmm_mean, dmm_err, chi_s, binder, tau_int]
    let mut out = vec![runs.len() as f64, VIA_B_BETAS.len() as f64, 8.0];
    for run in &runs {
        out.extend_from_slice(&[
            run.n_elem as f64,
            run.matter_mode as f64,
            run.swap_acceptance,
            run.beta_c_est,
            run.chi_peak,
        ]);
        if run.replicas.len() == VIA_B_BETAS.len() {
            for rep in &run.replicas {
                out.extend_from_slice(&[
                    rep.beta,
                    rep.s_mean,
                    rep.s_err,
                    rep.dmm_mean,
                    rep.dmm_err,
                    rep.chi_s,
                    rep.binder,
                    rep.tau_int,
                ]);
            }
        } else {
            for &beta in &VIA_B_BETAS {
                out.extend_from_slice(&[
                    beta,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                ]);
            }
        }
    }
    out
}

/// Resultado continuo del muestreo multicanónico / Wang–Landau en conjuntos causales 2D.
#[derive(Clone, Debug)]
pub struct WlResult {
    pub n_elem: usize,
    pub nf: usize,
    pub m_scalar: f64,
    pub beta_c_wl: f64,
    pub chi_peak_wl: f64,
    pub binder_min_wl: f64,
    pub latent_heat: f64,   // (S_+ − S_−) / N entre los dos picos de P_{β_c}(S)
    pub barrier_df: f64,    // altura de la barrera de energía libre ΔF en β_c (> 0 = 1.er orden!)
    pub dmm_b0: f64,
    pub visited_frac: f64,
}

/// Fase 20 (Vía B — Wang–Landau + fase multicanónica exacta con balance detallado):
/// Construye la densidad de estados logarítmica g(S_BD) sobre la ventana que abarca la fase de
/// variedad plana (S ≈ 0) y la fase cristalina de Surya (S/N > 0), eliminando por completo el
/// cuello de botella de intercambio de Parallel Tempering sobre la barrera de primer orden!
/// Después congela g(S) y realiza una corrida multicanónica de producción exacta para reponderar
/// de forma continua en β ∈ [0,00; 0,35] (paso Δβ = 0,002) y extraer β_c, χ_pico, B₄_mín, calor
/// latente Δs y barrera de energía libre ΔF.
pub fn run_via_b_wang_landau_2d(
    n_elem: usize,
    nf: usize,
    m_scalar: f64,
    steps_per_stage: usize,
    seed: u64,
) -> WlResult {
    let n = n_elem.clamp(16, 72);
    let nf = nf.min(64);
    let nan_wl = |ms: f64| WlResult {
        n_elem: n,
        nf,
        m_scalar: ms,
        beta_c_wl: f64::NAN,
        chi_peak_wl: f64::NAN,
        binder_min_wl: f64::NAN,
        latent_heat: f64::NAN,
        barrier_df: f64::NAN,
        dmm_b0: f64::NAN,
        visited_frac: 0.0,
    };
    if !m_scalar.is_finite() {
        return nan_wl(m_scalar);
    }
    // Acotar `m_scalar` al régimen de estabilidad discreta de Johnston (|1 − m²/2| ≤ 1 ⇔ |m| ≤ 2).
    let m_scalar = m_scalar.clamp(-2.0, 2.0);
    #[cfg(target_arch = "wasm32")]
    let steps_per_stage = steps_per_stage.clamp(100, 10_000);
    #[cfg(not(target_arch = "wasm32"))]
    let steps_per_stage = steps_per_stage.clamp(100, 200_000);
    // Ventana física adaptada a N que abarca íntegramente la fase plana (S/N ≈ 0),
    // el valle de coexistencia y el pico cristalino de Surya en β_c sin bines inalcanzables!
    let s_top_mult: i64 = if n <= 24 { 12 } else if n <= 32 { 14 } else if n <= 40 { 15 } else { 17 };
    let s_lo: i64 = -(n as i64);
    let s_hi_raw: i64 = (n as i64) * s_top_mult;
    let n_bins_target: usize = 28;
    // S_BD comparte siempre la paridad de N (salta en pasos de 2): fijar el ancho de bin a un entero
    // par 2k garantiza exactamente k enteros permitidos por bin sin sesgo diente de sierra, y acotar
    // n_bins a span_raw / bin_w_int evita bines muertos inalcanzables por encima de s_hi_raw.
    let span_raw = (s_hi_raw - s_lo).max(2 * n_bins_target as i64);
    let k_per_bin = (span_raw + 2 * n_bins_target as i64 - 1) / (2 * n_bins_target as i64);
    let bin_w_int: i64 = 2 * k_per_bin;
    let n_bins: usize = ((span_raw / bin_w_int) as usize).clamp(16, n_bins_target);
    let s_hi: i64 = s_lo + bin_w_int * n_bins as i64;
    let bin_w_f = bin_w_int as f64;
    let to_bin = |s: f64| -> Option<usize> {
        if !s.is_finite() || s < s_lo as f64 || s >= s_hi as f64 {
            None
        } else {
            Some((((s - s_lo as f64) / bin_w_f).floor() as usize).min(n_bins - 1))
        }
    };
    let bin_center = |b: usize| -> f64 { s_lo as f64 + (b as f64 + 0.5) * bin_w_f };

    let mut rng = SplitMix64::new(seed ^ ((n as u64) << 20) ^ (nf as u64).wrapping_mul(0x9E37_79B9));
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.next_usize_bounded(i + 1);
        perm.swap(i, j);
    }
    let need_mat = nf > 0;
    let nf_f = nf as f64;
    let pairs_tot = (n * (n - 1)) as f64;
    let mut sc = OrderEvalScratch::new(n, need_mat);
    let (mut s_cur, mut m_cur, mut r_cur) = eval_2order_fast_scratch(&perm, m_scalar, need_mat, &mut sc);
    for _ in 0..10_000 {
        if to_bin(s_cur).is_some() && m_cur.is_finite() {
            break;
        }
        for i in (1..n).rev() {
            let j = rng.next_usize_bounded(i + 1);
            perm.swap(i, j);
        }
        let e = eval_2order_fast_scratch(&perm, m_scalar, need_mat, &mut sc);
        s_cur = e.0;
        m_cur = e.1;
        r_cur = e.2;
    }
    if to_bin(s_cur).is_none() || !m_cur.is_finite() {
        // Respaldo determinista garantizado dentro de [s_lo, s_hi): cadena identidad con S_BD = N.
        for (idx, slot) in perm.iter_mut().enumerate() {
            *slot = idx;
        }
        let e = eval_2order_fast_scratch(&perm, m_scalar, need_mat, &mut sc);
        s_cur = e.0;
        m_cur = e.1;
        r_cur = e.2;
    }
    let Some(mut b_cur) = to_bin(s_cur) else {
        return nan_wl(m_scalar);
    };
    if !m_cur.is_finite() {
        return nan_wl(m_scalar);
    }
    let mut gr_cur = if need_mat { sc.gr[..n * n].to_vec() } else { Vec::new() };

    // 1. Wang–Landau controlado por planitud de histograma (Landau–Tsai–Exler / Belardinelli–Pereyra):
    //    Partimos de la pendiente lineal cercana a β_c(N) para evitar muros artificiales en bines no
    //    visitados, y reducimos ln f ← ln f / 2 SOLO cuando el histograma de etapa cubra ≥ 75 % de los
    //    bines (permitiendo hasta 4 etapas extra si aún se está aplanando la barrera global!).
    let beta0 = if n <= 24 { 0.122 } else if n <= 32 { 0.106 } else if n <= 40 { 0.095 } else { 0.088 };
    let mut g: Vec<f64> = (0..n_bins).map(|b| -beta0 * bin_center(b)).collect();
    let mut ln_f = 0.10f64;
    let mut h_st = vec![0u64; n_bins];
    let mut wl_visited = vec![false; n_bins];
    let stage_budget = steps_per_stage.saturating_mul(7).max(8000);
    let mut halves = 0usize;
    let mut total_st = 0usize;
    while halves < 7 && total_st < 13 {
        total_st += 1;
        h_st.fill(0);
        for step in 1..=stage_budget {
            let a = rng.next_usize_bounded(n);
            let mut b = rng.next_usize_bounded(n - 1);
            if b >= a {
                b += 1;
            }
            perm.swap(a, b);
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let gr_hint = if need_mat { Some((gr_cur.as_slice(), lo, hi)) } else { None };
            let (sn, mn, rn) = eval_2order_fast_swap(&perm, m_scalar, need_mat, gr_hint, &mut sc);
            if !mn.is_finite() {
                return nan_wl(m_scalar);
            }
            if let Some(bn) = to_bin(sn) {
                let dw = (g[b_cur] - g[bn]) - nf_f * (mn - m_cur);
                if dw.is_finite() && (dw >= 0.0 || rng.next_f64() < dw.exp()) {
                    s_cur = sn;
                    m_cur = mn;
                    r_cur = rn;
                    b_cur = bn;
                    if need_mat {
                        std::mem::swap(&mut gr_cur, &mut sc.gr);
                    }
                } else {
                    perm.swap(a, b);
                }
            } else {
                perm.swap(a, b);
            }
            g[b_cur] += ln_f;
            h_st[b_cur] += 1;
            wl_visited[b_cur] = true;
            if step % 600 == 0 && step >= 1800 {
                let vis_cnt = h_st.iter().filter(|&&c| c > 0).count();
                if vis_cnt * 10 >= n_bins * 8 {
                    let sum_h: u64 = h_st.iter().sum();
                    let min_h = h_st.iter().copied().filter(|&c| c > 0).min().unwrap_or(0);
                    let mean_h = sum_h as f64 / vis_cnt as f64;
                    if (min_h as f64) >= 0.55 * mean_h {
                        break;
                    }
                }
            }
        }
        let vis_cnt = h_st.iter().filter(|&&c| c > 0).count();
        let g_ref = g[n_bins / 2];
        for gv in g.iter_mut() {
            *gv -= g_ref;
        }
        if vis_cnt * 10 >= n_bins * 8 || total_st >= 7 {
            ln_f *= 0.5;
            halves += 1;
        }
    }
    // Ajuste multicanónico final de Berg–Neuhaus antes de congelar g(S): elimina cualquier inclinación
    // residual solo cuando la etapa final cubrió ≥ 80 % de los bines, acotando la corrección por bin
    // para que un bin de borde con 1–2 visitas no cave un pozo artificial que atrape la producción.
    let vis_final = h_st.iter().filter(|&&c| c > 0).count();
    let mean_hf = if vis_final > 0 {
        h_st.iter().sum::<u64>() as f64 / vis_final as f64
    } else {
        0.0
    };
    if vis_final * 10 >= n_bins * 8 && mean_hf > 5.0 {
        for b in 0..n_bins {
            if h_st[b] > 0 {
                g[b] += 0.65 * ((h_st[b] as f64) / mean_hf).ln().clamp(-1.5, 1.5);
            }
        }
        let g_ref = g[n_bins / 2];
        for gv in g.iter_mut() {
            *gv -= g_ref;
        }
    }

    // 2. Fase multicanónica de producción con g(b) CONGELADO (balance detallado 100 % exacto!):
    //    Primero ejecutamos un burn-in con `g` fijo tras el ajuste de Berg–Neuhaus para eliminar
    //    cualquier sesgo transitorio antes de acumular `exact_hist`/`bin_hist`.
    let n_exact = (s_hi - s_lo).max(1) as usize;
    let mut exact_hist = vec![0u64; n_exact];
    let mut exact_d_sum = vec![0.0f64; n_exact];
    let mut bin_hist = vec![0u64; n_bins];
    let prod_steps = steps_per_stage.saturating_mul(14).max(20000);
    let prod_therm = (prod_steps / 6).max(2000);
    for step_idx in 0..(prod_therm + prod_steps) {
        let a = rng.next_usize_bounded(n);
        let mut b = rng.next_usize_bounded(n - 1);
        if b >= a {
            b += 1;
        }
        perm.swap(a, b);
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let gr_hint = if need_mat { Some((gr_cur.as_slice(), lo, hi)) } else { None };
        let (sn, mn, rn) = eval_2order_fast_swap(&perm, m_scalar, need_mat, gr_hint, &mut sc);
        if !mn.is_finite() {
            return nan_wl(m_scalar);
        }
        if let Some(bn) = to_bin(sn) {
            let dw = (g[b_cur] - g[bn]) - nf_f * (mn - m_cur);
            if dw.is_finite() && (dw >= 0.0 || rng.next_f64() < dw.exp()) {
                s_cur = sn;
                m_cur = mn;
                r_cur = rn;
                b_cur = bn;
                if need_mat {
                    std::mem::swap(&mut gr_cur, &mut sc.gr);
                }
            } else {
                perm.swap(a, b);
            }
        } else {
            perm.swap(a, b);
        }
        if step_idx >= prod_therm {
            bin_hist[b_cur] += 1;
            let s_int = s_cur.round() as i64;
            if s_int >= s_lo && s_int < s_hi {
                let si = (s_int - s_lo) as usize;
                exact_hist[si] += 1;
                exact_d_sum[si] += mm_dim_2d(2.0 * r_cur as f64 / pairs_tot);
            }
        }
    }

    // Densidad de estados logarítmica exacta en cada entero S visitado: ln Ω(S) = g(b(S)) + ln H_exact(S)
    let mut visited_s: Vec<(usize, f64, f64, f64)> = Vec::new();
    for si in 0..n_exact {
        if exact_hist[si] > 0 {
            let s_val = (s_lo + si as i64) as f64;
            if let Some(b) = to_bin(s_val) {
                let h = exact_hist[si] as f64;
                visited_s.push((b, g[b] + h.ln(), s_val, exact_d_sum[si] / h));
            }
        }
    }
    let visited_bins = bin_hist.iter().filter(|&&c| c > 0).count();
    let visited_frac = visited_bins as f64 / n_bins.max(1) as f64;

    // 3. Reponderación canónica continua EXACTA sobre estados enteros S en β ∈ [0,00; 0,35] (Δβ = 0,002)
    let eval_beta = |beta: f64| -> (f64, f64, f64, f64, Vec<f64>, f64, f64) {
        if visited_s.is_empty() {
            return (0.0, 0.0, 0.0, 2.0, vec![0.0; n_bins], 0.0, 1.0);
        }
        let mut max_lw = f64::NEG_INFINITY;
        for &(_, ge, sv, _) in &visited_s {
            max_lw = max_lw.max(ge + beta * sv);
        }
        let mut z = 0.0;
        let mut m1 = 0.0;
        let mut dm = 0.0;
        let mut p_by_bin = vec![0.0f64; n_bins];
        for &(b, ge, sv, dbar) in &visited_s {
            let w = (ge + beta * sv - max_lw).exp();
            z += w;
            m1 += w * sv;
            dm += w * dbar;
            p_by_bin[b] += w;
        }
        let z_safe = z.max(1e-300);
        let mean_s = m1 / z_safe;
        let mean_d = dm / z_safe;
        let mut mu2 = 0.0;
        let mut mu4 = 0.0;
        for &(_, ge, sv, _) in &visited_s {
            let w = (ge + beta * sv - max_lw).exp() / z_safe;
            let d = sv - mean_s;
            let d2 = d * d;
            mu2 += w * d2;
            mu4 += w * d2 * d2;
        }
        let chi = mu2 / n as f64;
        let binder = if mu2 > 1e-20 { 1.0 - mu4 / (3.0 * mu2 * mu2) } else { 0.0 };
        for pb in &mut p_by_bin {
            *pb /= z_safe;
        }
        (mean_s / n as f64, chi, binder, mean_d, p_by_bin, max_lw, z_safe)
    };

    let (_, _, _, dmm_b0, _, _, _) = eval_beta(0.0);
    let mut best_chi = -1.0f64;
    let mut beta_c = f64::NAN;
    let mut binder_min = f64::INFINITY;
    let mut any_chi_nan = false;
    let mut any_binder_nan = false;
    for step in 0..=175 {
        let beta = step as f64 * 0.002;
        let (mean_s_per_n, chi, b4, _, _, _, _) = eval_beta(beta);
        if !chi.is_finite() {
            any_chi_nan = true;
        } else if chi > best_chi {
            best_chi = chi;
            beta_c = beta;
        }
        // Evitar la explosión artificial de curtosis cuando la cola cristalina se aplasta contra s_hi
        let mean_s = mean_s_per_n * n as f64;
        if !mean_s.is_finite() {
            any_binder_nan = true;
        } else if mean_s >= s_lo as f64 + bin_w_f && mean_s <= s_hi as f64 - bin_w_f {
            if !b4.is_finite() {
                any_binder_nan = true;
            } else if b4 < binder_min {
                binder_min = b4;
            }
        }
    }

    // 4. Calor latente Δs y barrera de energía libre ΔF en β_c (dos picos a ambos lados de ⟨S⟩_{β_c})
    let (latent_heat, barrier_df) = if any_chi_nan || !beta_c.is_finite() || !best_chi.is_finite() || best_chi < 0.0 {
        (f64::NAN, f64::NAN)
    } else {
        let (mean_s_c, _, _, _, p_by_bin, max_lw_c, z_c) = eval_beta(beta_c);
        if !mean_s_c.is_finite() || !z_c.is_finite() || z_c <= 0.0 {
            (f64::NAN, f64::NAN)
        } else {
            let split_b = ((mean_s_c * n as f64 - s_lo as f64) / bin_w_f).floor().clamp(1.0, (n_bins - 2) as f64) as usize;
            let mut b_lo_pk = 0usize;
            let mut p_lo_pk = 0.0f64;
            for (b, &pb) in p_by_bin.iter().enumerate().take(split_b + 1) {
                if pb > p_lo_pk {
                    p_lo_pk = pb;
                    b_lo_pk = b;
                }
            }
            let mut b_hi_pk = split_b + 1;
            let mut p_hi_pk = 0.0f64;
            for (b, &pb) in p_by_bin.iter().enumerate().skip(split_b + 1) {
                if pb > p_hi_pk {
                    p_hi_pk = pb;
                    b_hi_pk = b;
                }
            }
            if p_lo_pk > 1e-6 && p_hi_pk > 1e-6 && b_hi_pk > b_lo_pk + 1 {
                let mut p_min = f64::INFINITY;
                let mut calibrated_valley = false;
                for (b, &pb) in p_by_bin.iter().enumerate().take(b_hi_pk).skip(b_lo_pk + 1) {
                    if pb > 0.0 {
                        calibrated_valley = true;
                        if pb < p_min {
                            p_min = pb;
                        }
                    } else if wl_visited[b] {
                        // Un bin visitado en WL (g[b] calibrado) sin cuentas en producción acota P por ≤ 0.5 cuentas.
                        // Los bines nunca visitados en WL se excluyen para no fabricar una barrera a partir del prior.
                        calibrated_valley = true;
                        let pb_eff = (0.5 * (g[b] + beta_c * bin_center(b) - max_lw_c).exp() / z_c).max(1e-300);
                        if pb_eff < p_min {
                            p_min = pb_eff;
                        }
                    }
                }
                let p_ref = p_lo_pk.min(p_hi_pk);
                let df = if !calibrated_valley {
                    f64::NAN
                } else if p_min.is_finite() && p_min < p_ref {
                    (p_ref / p_min).ln()
                } else {
                    0.0
                };
                let lh = (bin_center(b_hi_pk) - bin_center(b_lo_pk)) / n as f64;
                (lh, df)
            } else {
                (0.0, 0.0)
            }
        }
    };

    WlResult {
        n_elem: n,
        nf,
        m_scalar,
        beta_c_wl: if !any_chi_nan && best_chi.is_finite() && best_chi >= 0.0 { beta_c } else { f64::NAN },
        chi_peak_wl: if !any_chi_nan && best_chi.is_finite() && best_chi >= 0.0 { best_chi } else { f64::NAN },
        binder_min_wl: if !any_binder_nan && binder_min.is_finite() { binder_min } else { f64::NAN },
        latent_heat,
        barrier_df,
        dmm_b0,
        visited_frac,
    }
}

/// Barrido en β = 0 de la masa escalar m ∈ {0,05; 0,25; 0,80; 2,00} (N_f = 1) y del número de
/// especies cuánticas N_f ∈ {0, 1, 2, 4, 8} (m = 0,80) mediante Metropolis directo en la fase plana
/// Ejecuta una cadena Metropolis en β = 0 para conjuntos causales 2D + `nf` escalares Sorkin–Johnston,
/// devolviendo `(d_hist, s_hist)` tras termalización (`sweeps / 3`) o `None` ante valores no finitos (B-11).
fn run_beta0_mc_chain(
    n: usize,
    nf: usize,
    m_scalar: f64,
    sweeps: usize,
    collect_s: bool,
    rng: &mut SplitMix64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.next_usize_bounded(i + 1);
        perm.swap(i, j);
    }
    let pairs_tot = (n * (n - 1)) as f64;
    let mut sc = OrderEvalScratch::new(n, nf > 0);
    let (mut s_cur, mut m_cur, mut r_cur) = eval_2order_fast_scratch(&perm, m_scalar, nf > 0, &mut sc);
    if !(m_cur.is_finite() && (!collect_s || s_cur.is_finite())) {
        return None;
    }
    let therm = sweeps / 3;
    let moves = (n / 2).max(6);
    let mut d_hist = Vec::with_capacity(sweeps - therm);
    let mut s_hist = if collect_s { Vec::with_capacity(sweeps - therm) } else { Vec::new() };
    for sw in 0..sweeps {
        for _ in 0..moves {
            let a = rng.next_usize_bounded(n);
            let mut b = rng.next_usize_bounded(n - 1);
            if b >= a {
                b += 1;
            }
            perm.swap(a, b);
            let (sn, mn, rn) = eval_2order_fast_scratch(&perm, m_scalar, nf > 0, &mut sc);
            if !(mn.is_finite() && (!collect_s || sn.is_finite())) {
                return None;
            }
            let dw = -(nf as f64) * (mn - m_cur);
            if collect_s && !dw.is_finite() {
                return None;
            }
            if dw.is_finite() && (dw >= 0.0 || rng.next_f64() < dw.exp()) {
                s_cur = sn;
                m_cur = mn;
                r_cur = rn;
            } else {
                perm.swap(a, b);
            }
        }
        if sw >= therm {
            d_hist.push(mm_dim_2d(2.0 * r_cur as f64 / pairs_tot));
            if collect_s {
                s_hist.push(s_cur / n as f64);
            }
        }
    }
    Some((d_hist, s_hist))
}

/// Barrido de masa `m_scalar` y número de especies `N_f ∈ {0, 1, 2, 4, 8}` en β = 0
/// (donde τ_int ≈ 0,6, sin barreras metaestables!).
pub fn run_via_b_matter_mass_nf_sweep(n_elem: usize, sweeps: usize, seed: u64) -> Vec<[f64; 5]> {
    let n = n_elem.clamp(16, 48);
    #[cfg(target_arch = "wasm32")]
    let sweeps = sweeps.clamp(12, 20_000);
    #[cfg(not(target_arch = "wasm32"))]
    let sweeps = sweeps.clamp(12, 500_000);
    let specs: [(usize, f64); 8] = [
        // Barrido de masa m (N_f = 1): casi sin masa → masivo
        (1, 0.05),
        (1, 0.25),
        (1, 0.80),
        (1, 2.00),
        // Barrido de especies N_f (m = 0,80): 0, 2, 4, 8
        (0, 0.80),
        (2, 0.80),
        (4, 0.80),
        (8, 0.80),
    ];
    let run_one = |(idx, (nf, ms)): (usize, (usize, f64))| -> [f64; 5] {
        let mut rng = SplitMix64::new(seed ^ (idx as u64 + 1).wrapping_mul(0x9E37_79B9));
        let Some((d_hist, _)) = run_beta0_mc_chain(n, nf, ms, sweeps, false, &mut rng) else {
            return [nf as f64, ms, f64::NAN, f64::NAN, f64::NAN];
        };
        let tau = integrated_autocorr_time(&d_hist);
        let (dm, de) = match adaptive_bootstrap_block_len(d_hist.len(), tau) {
            Some(blk) => block_bootstrap_mean_err(&d_hist, blk, 140, seed ^ (idx as u64).wrapping_mul(733)),
            None => (f64::NAN, f64::NAN),
        };
        [nf as f64, ms, dm, de, tau]
    };

    let indexed_specs: Vec<(usize, (usize, f64))> = specs.into_iter().enumerate().collect();
    par_map(&indexed_specs, |&t| run_one(t))
}

/// Evalúa un único punto (N, N_f, m_scalar) en β = 0 mediante Metropolis directo con barras de
/// block bootstrap y τ_int de Madras–Sokal (usado para el escalado de tamaño finito de la
/// transición a gran N_f ∈ {0, 2, 4, 6, 8} en N ∈ {24, 36, 48}).
pub fn run_via_b_large_nf_point(
    n_elem: usize,
    nf: usize,
    m_scalar: f64,
    sweeps: usize,
    seed: u64,
) -> [f64; 5] {
    let n = n_elem.clamp(16, 64);
    let nf = nf.min(64);
    if !m_scalar.is_finite() {
        return [n as f64, nf as f64, f64::NAN, f64::NAN, f64::NAN];
    }
    let m_scalar = m_scalar.clamp(-2.0, 2.0);
    #[cfg(target_arch = "wasm32")]
    let sweeps = sweeps.clamp(12, 20_000);
    #[cfg(not(target_arch = "wasm32"))]
    let sweeps = sweeps.clamp(12, 500_000);
    let mut rng = SplitMix64::new(seed ^ ((n as u64) << 18) ^ (nf as u64).wrapping_mul(0x9E37_79B9));
    let Some((d_hist, _)) = run_beta0_mc_chain(n, nf, m_scalar, sweeps, false, &mut rng) else {
        return [n as f64, nf as f64, f64::NAN, f64::NAN, f64::NAN];
    };
    let tau = integrated_autocorr_time(&d_hist);
    let (dm, de) = match adaptive_bootstrap_block_len(d_hist.len(), tau) {
        Some(blk) => block_bootstrap_mean_err(&d_hist, blk, 160, seed ^ 0xBEEF),
        None => (f64::NAN, f64::NAN),
    };
    [n as f64, nf as f64, dm, de, tau]
}

/// Versión compacta WASM / test de la Fase 20 (Vía B): Wang–Landau multicanónico en N = 20, 28
/// (gravedad pura + Sorkin–Johnston N_f = 1) + barrido de masa m y especies N_f = 0..8 en β = 0.
pub fn run_via_b_wl_and_matter_sweep(steps_per_stage: usize) -> Vec<f64> {
    let st = steps_per_stage.clamp(1200, 12000);
    let wl_tasks: Vec<(usize, (usize, usize))> = [(20usize, 0usize), (28, 0), (20, 1), (28, 1)]
        .into_iter()
        .enumerate()
        .collect();
    let wl_res: Vec<WlResult> = par_map(&wl_tasks, |&(i, (n, nf))| {
        run_via_b_wang_landau_2d(n, nf, 0.8, st, 0x20B0_1111 ^ (i as u64).wrapping_mul(7919))
    });

    let sweep = run_via_b_matter_mass_nf_sweep(24, 420, 0x20B0_5555);
    // Salida:
    // Cabecera (2): [n_wl (4), n_sweep (8)]
    // 4 × [N, Nf, beta_c_wl, chi_peak_wl, binder_min_wl, latent_heat, barrier_df, dmm_b0, visited_frac] (9 floats)
    // 8 × [Nf, m_scalar, dmm_mean, dmm_err, tau_int] (5 floats)
    let mut out = vec![wl_res.len() as f64, sweep.len() as f64];
    for w in &wl_res {
        out.extend_from_slice(&[
            w.n_elem as f64,
            w.nf as f64,
            w.beta_c_wl,
            w.chi_peak_wl,
            w.binder_min_wl,
            w.latent_heat,
            w.barrier_df,
            w.dmm_b0,
            w.visited_frac,
        ]);
    }
    for s in &sweep {
        out.extend_from_slice(s);
    }
    out
}

/// Exportación WASM libre (sin estado) de Vía B Fase 18 (`via_b_causal_pt_scaling`).
#[wasm_bindgen]
pub fn batch_via_b_causal_pt_scaling(n_small: u32, n_large: u32, sweeps: u32) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let (ns, nl, sw) = ((n_small as usize).clamp(14, 24), (n_large as usize).clamp(16, 28), (sweeps as usize).clamp(150, 600));
    #[cfg(not(target_arch = "wasm32"))]
    let (ns, nl, sw) = (n_small as usize, n_large as usize, (sweeps as usize).clamp(150, 2000));
    run_via_b_causal_pt_scaling(ns, nl, sw)
}

/// Exportación WASM libre (sin estado) de Vía B Fase 19 (`via_b_adaptive_fss`).
#[wasm_bindgen]
pub fn batch_via_b_adaptive_fss(sweeps: u32) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let sw = (sweeps as usize).clamp(120, 600);
    #[cfg(not(target_arch = "wasm32"))]
    let sw = sweeps as usize;
    run_via_b_adaptive_fss_compact(sw)
}

/// Exportación WASM libre (sin estado) de Vía B Fase 20 (`via_b_wl_and_matter_sweep`).
#[wasm_bindgen]
pub fn batch_via_b_wl_and_matter_sweep(steps_per_stage: u32) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let st = (steps_per_stage as usize).clamp(1200, 3600);
    #[cfg(not(target_arch = "wasm32"))]
    let st = steps_per_stage as usize;
    run_via_b_wl_and_matter_sweep(st)
}

/// Exportación WASM libre (sin estado) de convergencia multi-cadena R̂ (`via_b_multichain_rhat`).
#[wasm_bindgen]
pub fn batch_via_b_multichain_rhat(n_elem: u32, nf: u32, sweeps: u32, n_chains: u32) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let (n, sw, nc) = (
        (n_elem as usize).clamp(16, 32),
        (sweeps as usize).clamp(120, 1200),
        (n_chains as usize).clamp(2, 6),
    );
    #[cfg(not(target_arch = "wasm32"))]
    let (n, sw, nc) = (
        (n_elem as usize).clamp(16, 48),
        (sweeps as usize).clamp(120, 6000),
        (n_chains as usize).clamp(2, 8),
    );
    run_via_b_multichain_rhat(n, (nf as usize).min(4), 0.80, sw, nc, 0x2606_B001)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 18 (Vía B): Parallel Tempering sobre conjuntos causales 2D acoplados a materia cuántica
    /// de Sorkin–Johnston (N_f = 0, 1, 2) e Ising sobre enlaces en dos tamaños (escalado finito,
    /// susceptibilidad χ_S, Binder, block bootstrap y τ_int de Madras–Sokal).
    pub fn via_b_causal_pt_scaling(&self, n_small: u32, n_large: u32, sweeps: u32) -> Vec<f64> {
        batch_via_b_causal_pt_scaling(n_small, n_large, sweeps)
    }

    /// Fase 19 (Vía B): escalado de tamaño finito (FSS) con escalera adaptativa de 20 réplicas
    /// (Katzgraber–Trebst) en N ∈ {16, 22, 28} × 4 modelos de materia: ajusta χ_pico ∝ N^γ,
    /// extrapola d_MM(β=0, N → ∞) y β_c(∞), y mantiene alta tasa de intercambio de réplicas.
    pub fn via_b_adaptive_fss(&self, sweeps: u32) -> Vec<f64> {
        batch_via_b_adaptive_fss(sweeps)
    }

    /// Fase 20 (Vía B — Wang–Landau multicanónico + barrido de masa m y N_f = 0..8):
    /// supera el cuello de botella sobre la barrera de primer orden midiendo β_c continuo, calor
    /// latente Δs y barrera de energía libre ΔF, y comprueba la estabilidad de d_MM en m → 0 y N_f = 8.
    pub fn via_b_wl_and_matter_sweep(&self, steps_per_stage: u32) -> Vec<f64> {
        batch_via_b_wl_and_matter_sweep(steps_per_stage)
    }

    /// Prioridad 1 (Vía B — convergencia MCMC multi-cadena): ejecuta `n_chains` cadenas
    /// independientes en β = 0 (conjuntos causales 2D + N_f campos de Sorkin–Johnston) y calcula
    /// R̂ de Gelman–Rubin, split-R̂, d_MM medio, SEM y τ_int medio.
    pub fn via_b_multichain_rhat(&self, n_elem: u32, nf: u32, sweeps: u32, n_chains: u32) -> Vec<f64> {
        batch_via_b_multichain_rhat(n_elem, nf, sweeps, n_chains)
    }
}

/// Diagnóstico de convergencia multi-cadena de Gelman–Rubin (R̂ y split-R̂) sobre `n_chains`
/// cadenas independientes de Metropolis en β = 0 para conjuntos causales 2D + Sorkin–Johnston.
/// Devuelve `[N, N_f, n_chains, rhat_dmm, split_rhat_dmm, rhat_s, split_rhat_s, dmm_mean, dmm_sem, tau_mean]`.
pub fn run_via_b_multichain_rhat(
    n_elem: usize,
    nf: usize,
    m_scalar: f64,
    sweeps: usize,
    n_chains: usize,
    seed: u64,
) -> Vec<f64> {
    let n = n_elem.clamp(16, 48);
    let nf = nf.min(64);
    let nc = n_chains.clamp(2, 8);
    let sw = sweeps.clamp(120, 10_000);
    let nan_out = || {
        vec![
            n as f64,
            nf as f64,
            nc as f64,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ]
    };
    if !m_scalar.is_finite() {
        return nan_out();
    }
    let ms = m_scalar.clamp(-2.0, 2.0);

    type ChainSample = (Vec<f64>, Vec<f64>, f64);
    let chain_ids: Vec<usize> = (0..nc).collect();
    let chains_data: Vec<Option<ChainSample>> = par_map(&chain_ids, |&cid| {
        let mut rng = SplitMix64::new(seed ^ ((cid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let (d_hist, s_hist) = run_beta0_mc_chain(n, nf, ms, sw, true, &mut rng)?;
        let tau = integrated_autocorr_time(&d_hist);
        Some((d_hist, s_hist, tau))
    });

    if chains_data.iter().any(Option::is_none) {
        return nan_out();
    }
    let chains_ok: Vec<(Vec<f64>, Vec<f64>, f64)> = chains_data.into_iter().flatten().collect();

    let d_refs: Vec<&[f64]> = chains_ok.iter().map(|(d, _, _)| d.as_slice()).collect();
    let s_refs: Vec<&[f64]> = chains_ok.iter().map(|(_, s, _)| s.as_slice()).collect();
    let rhat_dmm = crate::research_io::gelman_rubin_rhat(&d_refs);
    let split_rhat_dmm = crate::research_io::split_gelman_rubin_rhat(&d_refs);
    let rhat_s = crate::research_io::gelman_rubin_rhat(&s_refs);
    let split_rhat_s = crate::research_io::split_gelman_rubin_rhat(&s_refs);
    let chain_means: Vec<f64> = chains_ok
        .iter()
        .map(|(d, _, _)| d.iter().sum::<f64>() / d.len().max(1) as f64)
        .collect();
    let (dmm_mean, dmm_sem) = crate::research_io::mean_and_sem(&chain_means);
    let tau_mean = chains_ok.iter().map(|(_, _, t)| *t).sum::<f64>() / nc as f64;

    vec![
        n as f64,
        nf as f64,
        nc as f64,
        rhat_dmm,
        split_rhat_dmm,
        rhat_s,
        split_rhat_s,
        dmm_mean,
        dmm_sem,
        tau_mean,
    ]
}
