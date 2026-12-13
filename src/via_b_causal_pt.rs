//! Fase 18 — Vía B: Gravedad cuántica de conjuntos causales 2D acoplada a materia cuántica de
//! Sorkin–Johnston y control de Ising mediante *Parallel Tempering* (intercambio de réplicas en β),
//! soporte hasta N = 128 elementos con máscaras `u128`, empaquetado de columnas para Cholesky rápido,
//! diagnóstico riguroso (τ_int de Madras–Sokal, *block bootstrap*, susceptibilidad χ_S, calor
//! específico C_v y cumulante de Binder) y escalado de tamaño finito β_c(N, N_f).

use crate::research_io::{block_bootstrap_mean_err, integrated_autocorr_time, lin_fit_r2, susceptibility_cv_binder};
#[cfg(not(target_arch = "wasm32"))]
use crate::research_io::{format_json_exp, format_json_f64, read_research_file_result, write_research_file};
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
    gr: &mut [f64],
    d_col: &mut [f64],
) -> (f64, usize) {
    let n = perm.len();
    let (fut, past, n_rel) = build_fut_past::<M, CAP>(perm);
    let (n1, n2, n3) = count_bd_intervals(n, &fut, &past);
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
    assert!(n <= 128, "eval_2order_bd_only requiere N <= 128 (recibido {n})");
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
    let n = perm.len();
    if n == 0 || n > 128 || !m_scalar.is_finite() {
        return Causal2OrderMetrics {
            s_bd: if !m_scalar.is_finite() { f64::NAN } else { 0.0 },
            s_mat: if !m_scalar.is_finite() { f64::NAN } else { 0.0 },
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
    gr.fill(0.0);
    d_col.fill(0.0);
    let c_mass = 0.5 * m_scalar * m_scalar;

    let (s_bd, n_rel) = if n <= 64 {
        eval_2order_bd_and_sj_typed::<u64, 64>(perm, c_mass, gr, d_col)
    } else {
        eval_2order_bd_and_sj_typed::<u128, 128>(perm, c_mass, gr, d_col)
    };

    // M = I + Δ^T Δ (triángulo inferior) y factorización de Cholesky compartida
    for i in 0..n {
        let ci = &d_col[(i * n)..((i + 1) * n)];
        for j in 0..=i {
            let cj = &d_col[(j * n)..((j + 1) * n)];
            let mut sum = if i == j { 1.0 } else { 0.0 };
            for k in 0..n {
                sum += ci[k] * cj[k];
            }
            mat[i * n + j] = sum;
        }
    }
    let log_det_half = crate::linalg::cholesky_half_log_det_lower(mat, n);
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
    let betas: Vec<f64> = betas.iter().map(|&b| clamp_finite(b, -10.0, 10.0, 0.0)).collect();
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
        perms.push(p);
        spins.push(sp);
        s_cur[r] = sb;
        m_cur[r] = mt;
        r_cur[r] = nr;
    }

    let n_meas = sweeps - therm;
    let mut s_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut sn_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut d_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut m_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut swap_tries = 0usize;
    let mut swap_accs = 0usize;
    let mut pair_tries = vec![0usize; m_rep.saturating_sub(1)];
    let mut pair_accs = vec![0usize; m_rep.saturating_sub(1)];

    let mut adj_cache: Vec<Option<[u128; 128]>> = vec![None; m_rep];
    let moves_per_sweep = (n / 2).max(6);
    for sw in 0..sweeps {
        // 1. Movimientos locales de Metropolis dentro de cada réplica
        for r in 0..m_rep {
            let beta = betas[r];
            for _ in 0..moves_per_sweep {
                let a = rng.next_usize_bounded(n);
                let mut b = rng.next_usize_bounded(n - 1);
                if b >= a {
                    b += 1;
                }
                perms[r].swap(a, b);
                let (sn, mn, rn) = if is_ising {
                    eval_2order_with_ising(&perms[r], &spins[r])
                } else {
                    eval_2order_fast_scratch(&perms[r], m_scalar, matter_mode > 0, &mut sc)
                };
                let dw = if is_ising {
                    beta * (sn - s_cur[r]) - j_ising * (mn - m_cur[r])
                } else {
                    beta * (sn - s_cur[r]) - nf * (mn - m_cur[r])
                };
                if dw >= 0.0 || rng.next_f64() < dw.exp() {
                    s_cur[r] = sn;
                    m_cur[r] = mn;
                    r_cur[r] = rn;
                    if is_ising {
                        adj_cache[r] = None;
                    }
                } else {
                    perms[r].swap(a, b);
                }
            }
            // Si hay espines de Ising, hacemos además un barrido O(deg) de giro de espines a orden fijo
            if is_ising {
                ising_spin_sweep_fixed_order(&perms[r], &mut adj_cache[r], &mut spins[r], &mut m_cur[r], j_ising, &mut rng);
            }
        }

        // 2. Intercambio de réplicas adyacentes (Parallel Tempering con balance detallado exacto)
        // Como todas las réplicas comparten N_f (o J_Ising), la acción de materia se cancela exactamente!
        let start = sw % 2;
        let mut r = start;
        while r + 1 < m_rep {
            let dw = (betas[r + 1] - betas[r]) * (s_cur[r] - s_cur[r + 1]);
            swap_tries += 1;
            pair_tries[r] += 1;
            if dw >= 0.0 || rng.next_f64() < dw.exp() {
                perms.swap(r, r + 1);
                spins.swap(r, r + 1);
                adj_cache.swap(r, r + 1);
                s_cur.swap(r, r + 1);
                m_cur.swap(r, r + 1);
                r_cur.swap(r, r + 1);
                swap_accs += 1;
                pair_accs[r] += 1;
            }
            r += 2;
        }

        if sw >= therm {
            for r in 0..m_rep {
                s_hist[r].push(s_cur[r]);
                sn_hist[r].push(s_cur[r] / n as f64);
                d_hist[r].push(mm_dim_2d(2.0 * r_cur[r] as f64 / pairs_tot));
                m_hist[r].push(m_cur[r] / n as f64);
            }
        }
    }

    let mut replicas = Vec::with_capacity(m_rep);
    let mut best_chi = -1.0f64;
    let mut best_beta_c = 0.0;
    let mut best_chi_main = -1.0f64;
    let mut best_beta_c_main = 0.0;
    let mut binder_min_main = f64::INFINITY;
    let mut beta_zero_idx = 0usize;
    let mut best_zero_dist = f64::INFINITY;
    for r in 0..m_rep {
        let tau = integrated_autocorr_time(&sn_hist[r]);
        let blk = ((2.0 * tau).ceil() as usize).clamp(2, 24);
        let (sm, se) = block_bootstrap_mean_err(&sn_hist[r], blk, 160, seed ^ (r as u64 * 131));
        let (dm, de) = block_bootstrap_mean_err(&d_hist[r], blk, 160, seed ^ (r as u64 * 997));
        let (chi, cv, binder) = susceptibility_cv_binder(&s_hist[r], betas[r], n);
        let mm = m_hist[r].iter().sum::<f64>() / m_hist[r].len().max(1) as f64;
        if betas[r].abs() < best_zero_dist {
            best_zero_dist = betas[r].abs();
            beta_zero_idx = r;
        }
        // El pico de susceptibilidad en la rama positiva β ≥ 0 localiza β_c(N, N_f) de la transición de Surya
        if betas[r] >= 0.0 && chi > best_chi {
            best_chi = chi;
            best_beta_c = betas[r];
        }
        // Ventana principal de la transición variedad ↔ cristalina de Surya: β ∈ [0,00; 0,35]
        if betas[r] >= 0.0 && betas[r] <= 0.35 {
            if chi > best_chi_main {
                best_chi_main = chi;
                best_beta_c_main = betas[r];
            }
            if binder < binder_min_main {
                binder_min_main = binder;
            }
        }
        replicas.push(PtReplicaResult {
            beta: betas[r],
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

    let min_pair_swap = pair_accs
        .iter()
        .zip(&pair_tries)
        .map(|(&a, &t)| a as f64 / t.max(1) as f64)
        .fold(1.0f64, f64::min);

    PtRunResult {
        n_elem: n,
        matter_mode,
        swap_acceptance: swap_accs as f64 / swap_tries.max(1) as f64,
        min_pair_swap,
        beta_c_est: best_beta_c,
        chi_peak: best_chi,
        beta_c_main: best_beta_c_main,
        chi_peak_main: best_chi_main,
        binder_min_main: if binder_min_main.is_finite() { binder_min_main } else { 0.0 },
        beta_zero_idx,
        replicas,
    }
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

/// Valida que la etiqueta de checkpoint contenga solo `[A-Za-z0-9_-]`.
#[cfg(not(target_arch = "wasm32"))]
fn sanitize_ckpt_tag(tag: &str) -> Option<&str> {
    if tag.is_empty() || tag.len() > 64 {
        return None;
    }
    if tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        Some(tag)
    } else {
        None
    }
}

/// Metadatos de un checkpoint JSON de Parallel Tempering (solo nativo).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct PtCheckpointMeta<'a> {
    tag: &'a str,
    n_elem: usize,
    matter_mode: i32,
    sweeps: usize,
    rng_seed: u64,
}

/// Serializa un *checkpoint* JSON ligero y reanudable de una corrida PT (solo nativo),
/// incluyendo metadatos (`n_elem`, `matter_mode`), `rng_seed` y la escalera adaptada `betas`.
#[cfg(not(target_arch = "wasm32"))]
fn save_pt_checkpoint(
    meta: PtCheckpointMeta<'_>,
    betas: &[f64],
    perms: &[Vec<usize>],
    spins: &[Vec<i8>],
    res: &PtRunResult,
) {
    let PtCheckpointMeta { tag, n_elem, matter_mode, sweeps, rng_seed } = meta;
    let Some(clean_tag) = sanitize_ckpt_tag(tag) else {
        eprintln!("[via_b] etiqueta de checkpoint inválida rechazada: {:?}", tag);
        return;
    };
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&crate::research_io::build_provenance_json_fields());
    s.push_str(&format!(
        "  \"n_elem\": {},\n  \"matter_mode\": {},\n  \"sweeps\": {},\n  \"rng_seed\": {},\n",
        n_elem, matter_mode, sweeps, rng_seed
    ));
    s.push_str(&format!(
        "  \"swap_acc\": {},\n  \"min_pair_swap\": {},\n  \"beta_c_main\": {},\n  \"chi_peak_main\": {},\n  \"binder_min_main\": {},\n",
        format_json_f64(res.swap_acceptance, 6),
        format_json_f64(res.min_pair_swap, 6),
        format_json_f64(res.beta_c_main, 6),
        format_json_f64(res.chi_peak_main, 6),
        format_json_f64(res.binder_min_main, 6)
    ));
    s.push_str("  \"betas\": [");
    for (i, &b) in betas.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format_json_exp(b, 17));
    }
    s.push_str("],\n  \"perms\": [\n");
    for (r, p) in perms.iter().enumerate() {
        s.push_str("    [");
        for (i, v) in p.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&v.to_string());
        }
        s.push_str(if r + 1 < perms.len() { "],\n" } else { "]\n" });
    }
    s.push_str("  ],\n  \"spins\": [\n");
    for (r, sp) in spins.iter().enumerate() {
        s.push_str("    [");
        for (i, v) in sp.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&v.to_string());
        }
        s.push_str(if r + 1 < spins.len() { "],\n" } else { "]\n" });
    }
    s.push_str("  ]\n}\n");
    if let Err(e) = write_research_file(&format!("checkpoints/{}.json", clean_tag), &s) {
        PT_CHECKPOINT_IO_ERRORS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        eprintln!("[via_b] error guardando checkpoint {}: {}", clean_tag, e);
    }
}

#[cfg(not(target_arch = "wasm32"))]
static PT_CHECKPOINT_IO_ERRORS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Número acumulado de errores de E/S en checkpoints de Parallel Tempering (para código de salida CLI).
#[cfg(not(target_arch = "wasm32"))]
pub fn pt_checkpoint_io_error_count() -> usize {
    PT_CHECKPOINT_IO_ERRORS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct LoadedPtCheckpoint {
    pub(crate) betas: Vec<f64>,
    pub(crate) perms: Vec<Vec<usize>>,
    pub(crate) spins: Vec<Vec<i8>>,
    pub(crate) rng_seed: Option<u64>,
}

#[cfg(not(target_arch = "wasm32"))]
enum CkptLoadOutcome {
    Loaded(LoadedPtCheckpoint),
    NotFound,
    Corrupt(String),
}

/// Parsea y valida estrictamente el JSON de un checkpoint PT (anclaje de claves de objeto, rechazo
/// de comas finales, signo `+` ilegal, filas sin coma separadora y verificación de monotonicidad de `betas`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn parse_pt_checkpoint_json(
    txt: &str,
    n_elem: usize,
    matter_mode: i32,
    m_rep: usize,
) -> Option<LoadedPtCheckpoint> {
    let trimmed = txt.trim();
    if !(trimmed.starts_with('{') && trimmed.ends_with('}')) {
        return None;
    }

    // Validación estructural del objeto raíz: rechaza objetos concatenados (`{...}{...}`),
    // escapes inválidos, llaves/corchetes cruzados o desbalanceados y claves duplicadas en la raíz.
    {
        let bytes = trimmed.as_bytes();
        let mut i = 0usize;
        let mut stack: Vec<u8> = Vec::new();
        let mut root_keys: Vec<&[u8]> = Vec::new();
        while i < bytes.len() {
            match bytes[i] {
                b'{' | b'[' => {
                    stack.push(bytes[i]);
                    i += 1;
                }
                b'}' | b']' => {
                    let expected = if bytes[i] == b'}' { b'{' } else { b'[' };
                    if stack.pop() != Some(expected) {
                        return None;
                    }
                    // Si el objeto raíz se cierra antes del último byte, hay tokens concatenados o basura.
                    if stack.is_empty() && i + 1 != bytes.len() {
                        return None;
                    }
                    i += 1;
                }
                b'"' => {
                    let start = i;
                    i += 1;
                    let mut closed = false;
                    while i < bytes.len() {
                        if bytes[i] == b'\\' {
                            let &esc = bytes.get(i + 1)?;
                            if !esc.is_ascii() {
                                return None;
                            }
                            i += 2;
                        } else if bytes[i] == b'"' {
                            i += 1;
                            closed = true;
                            break;
                        } else {
                            i += 1;
                        }
                    }
                    if !closed {
                        return None;
                    }
                    if stack.len() == 1 && stack[0] == b'{' && trimmed[i..].trim_start().starts_with(':') {
                        let key_slice = &bytes[start..i];
                        if root_keys.contains(&key_slice) {
                            return None;
                        }
                        root_keys.push(key_slice);
                    }
                }
                _ => {
                    i += 1;
                }
            }
        }
        if !stack.is_empty() {
            return None;
        }
    }

    // Busca `"clave"` únicamente en posición de clave de objeto JSON (tras `{` o `,` fuera de strings).
    let after_key_colon = |key: &str| -> Option<&str> {
        let bytes = trimmed.as_bytes();
        let key_bytes = key.as_bytes();
        let mut i = 0usize;
        let mut depth = 0i32;
        while i < bytes.len() {
            match bytes[i] {
                b'{' | b'[' => {
                    depth += 1;
                    i += 1;
                }
                b'}' | b']' => {
                    depth -= 1;
                    i += 1;
                }
                b'"' => {
                    let start = i;
                    i += 1;
                    let mut closed = false;
                    while i < bytes.len() {
                        if bytes[i] == b'\\' {
                            // En JSON (RFC 8259) todo escape válido consume un byte ASCII tras `\`.
                            // Rechazar escapes truncados o bytes no ASCII impide OOB y cortes mid-UTF-8.
                            let &esc = bytes.get(i + 1)?;
                            if !esc.is_ascii() {
                                return None;
                            }
                            i += 2;
                        } else if bytes[i] == b'"' {
                            i += 1;
                            closed = true;
                            break;
                        } else {
                            i += 1;
                        }
                    }
                    if !closed {
                        return None;
                    }
                    if depth == 1 && &bytes[start..i] == key_bytes {
                        let rest = trimmed[i..].trim_start();
                        if let Some(after) = rest.strip_prefix(':') {
                            return Some(after.trim_start());
                        }
                    }
                }
                _ => {
                    i += 1;
                }
            }
        }
        None
    };

    let parse_i64_field = |key: &str| -> Option<i64> {
        let rest = after_key_colon(key)?;
        let mut end = 0usize;
        for (idx, b) in rest.bytes().enumerate() {
            if (idx == 0 && b == b'-') || b.is_ascii_digit() {
                end = idx + 1;
            } else {
                break;
            }
        }
        if end == 0 {
            return None;
        }
        let next = rest.as_bytes().get(end).copied();
        if !matches!(next, None | Some(b',' | b'}' | b' ' | b'\n' | b'\r' | b'\t')) {
            return None;
        }
        rest[..end].parse::<i64>().ok()
    };
    let parse_u64_field = |key: &str| -> Option<u64> {
        let rest = after_key_colon(key)?;
        let mut end = 0usize;
        for (idx, b) in rest.bytes().enumerate() {
            if b.is_ascii_digit() {
                end = idx + 1;
            } else {
                break;
            }
        }
        if end == 0 {
            return None;
        }
        let next = rest.as_bytes().get(end).copied();
        if !matches!(next, None | Some(b',' | b'}' | b' ' | b'\n' | b'\r' | b'\t')) {
            return None;
        }
        rest[..end].parse::<u64>().ok()
    };

    // Validar metadatos de compatibilidad
    if parse_i64_field("\"n_elem\"")? != n_elem as i64 {
        return None;
    }
    if parse_i64_field("\"matter_mode\"")? != matter_mode as i64 {
        return None;
    }
    let rng_seed = if after_key_colon("\"rng_seed\"").is_some() {
        Some(parse_u64_field("\"rng_seed\"")?)
    } else {
        None
    };

    // Parseo estricto RFC 8259 de array 1D de f64 ("betas"): rechaza comas finales y signo '+' ilegal
    let parse_f64_array = |key: &str| -> Option<Vec<f64>> {
        let rest = after_key_colon(key)?;
        let rest = rest.strip_prefix('[')?;
        let mut vals = Vec::new();
        let mut tok = String::new();
        let mut saw_ws_after_tok = false;
        let mut expect_val = false;
        let mut closed_at = None;
        for (pos, ch) in rest.char_indices() {
            match ch {
                ']' => {
                    if !tok.is_empty() {
                        let v = tok.parse::<f64>().ok()?;
                        if !v.is_finite() {
                            return None;
                        }
                        vals.push(v);
                    } else if expect_val {
                        return None;
                    }
                    closed_at = Some(pos + 1);
                    break;
                }
                ',' => {
                    if tok.is_empty() {
                        return None;
                    }
                    let v = tok.parse::<f64>().ok()?;
                    if !v.is_finite() {
                        return None;
                    }
                    vals.push(v);
                    tok.clear();
                    saw_ws_after_tok = false;
                    expect_val = true;
                }
                ' ' | '\n' | '\r' | '\t' => {
                    if !tok.is_empty() {
                        saw_ws_after_tok = true;
                    }
                }
                '+' => {
                    if saw_ws_after_tok || !matches!(tok.as_bytes().last(), Some(b'e' | b'E')) {
                        return None;
                    }
                    tok.push(ch);
                }
                '-' | '.' | 'e' | 'E' | '0'..='9' => {
                    if saw_ws_after_tok {
                        return None;
                    }
                    tok.push(ch);
                }
                _ => return None,
            }
        }
        let end_idx = closed_at?;
        let trailing = rest[end_idx..].trim_start();
        if !matches!(trailing.as_bytes().first(), Some(b',' | b'}')) {
            return None;
        }
        Some(vals)
    };

    // Parseo estricto de matriz JSON 2D de enteros: exige coma entre filas y rechaza cualquier carácter ilegal
    let parse_matrix = |key: &str| -> Option<Vec<Vec<i64>>> {
        let rest = after_key_colon(key)?;
        if !rest.starts_with('[') {
            return None;
        }
        let mut depth = 0i32;
        let mut rows = Vec::new();
        let mut cur = Vec::new();
        let mut num = String::new();
        let mut saw_ws_after_num = false;
        let mut expect_elem = false;
        let mut need_row_sep = false;
        let mut closed_at = None;
        for (pos, ch) in rest.char_indices() {
            match ch {
                '[' => {
                    if depth == 0 {
                        depth = 1;
                    } else if depth == 1 && num.is_empty() && !need_row_sep {
                        depth = 2;
                        expect_elem = false;
                    } else {
                        return None;
                    }
                }
                ']' => {
                    if depth == 2 {
                        if !num.is_empty() {
                            cur.push(num.parse::<i64>().ok()?);
                            num.clear();
                        } else if expect_elem {
                            return None;
                        }
                        saw_ws_after_num = false;
                        expect_elem = false;
                        rows.push(std::mem::take(&mut cur));
                        depth = 1;
                        need_row_sep = true;
                    } else if depth == 1 {
                        if expect_elem {
                            return None;
                        }
                        depth = 0;
                        closed_at = Some(pos + 1);
                        break;
                    } else {
                        return None;
                    }
                }
                ',' => {
                    if depth == 2 {
                        if num.is_empty() {
                            return None;
                        }
                        cur.push(num.parse::<i64>().ok()?);
                        num.clear();
                        saw_ws_after_num = false;
                        expect_elem = true;
                    } else if depth == 1 {
                        if !need_row_sep || expect_elem {
                            return None;
                        }
                        expect_elem = true;
                        need_row_sep = false;
                    } else {
                        return None;
                    }
                }
                ' ' | '\n' | '\r' | '\t' => {
                    if !num.is_empty() {
                        saw_ws_after_num = true;
                    }
                }
                '-' if depth == 2 && num.is_empty() && !saw_ws_after_num => {
                    num.push(ch);
                }
                '0'..='9' if depth == 2 && !saw_ws_after_num => {
                    num.push(ch);
                }
                _ => return None,
            }
        }
        let end_idx = closed_at?;
        if depth != 0 {
            return None;
        }
        let trailing = rest[end_idx..].trim_start();
        if !matches!(trailing.as_bytes().first(), Some(b',' | b'}')) {
            return None;
        }
        Some(rows)
    };

    let betas = parse_f64_array("\"betas\"")?;
    if betas.len() != m_rep
        || !betas.iter().all(|b| b.is_finite() && (-10.0..=10.0).contains(b))
        || !betas.windows(2).all(|w| w[0] <= w[1])
    {
        return None;
    }
    let p_rows = parse_matrix("\"perms\"")?;
    let s_rows = parse_matrix("\"spins\"")?;
    if p_rows.len() != m_rep || s_rows.len() != m_rep {
        return None;
    }
    let mut perms = Vec::with_capacity(m_rep);
    let mut spins = Vec::with_capacity(m_rep);
    let mut seen = vec![false; n_elem];
    for r in 0..m_rep {
        if p_rows[r].len() != n_elem || s_rows[r].len() != n_elem {
            return None;
        }
        seen.fill(false);
        let mut perm_row = Vec::with_capacity(n_elem);
        for &v in &p_rows[r] {
            if v < 0 || (v as usize) >= n_elem {
                return None;
            }
            let u = v as usize;
            if seen[u] {
                return None;
            }
            seen[u] = true;
            perm_row.push(u);
        }
        let mut spin_row = Vec::with_capacity(n_elem);
        for &v in &s_rows[r] {
            if v != -1 && v != 1 {
                return None;
            }
            spin_row.push(v as i8);
        }
        perms.push(perm_row);
        spins.push(spin_row);
    }
    Some(LoadedPtCheckpoint {
        betas,
        perms,
        spins,
        rng_seed,
    })
}

/// Intenta cargar estado completo (`betas`, `perms`, `spins`, `rng_seed`) desde un checkpoint existente
/// (solo nativo), distinguiendo ausencia (`NotFound`) de archivo corrupto/inaccesible (`Corrupt`).
#[cfg(not(target_arch = "wasm32"))]
fn load_pt_checkpoint_states(
    tag: &str,
    n_elem: usize,
    matter_mode: i32,
    m_rep: usize,
) -> CkptLoadOutcome {
    let Some(clean_tag) = sanitize_ckpt_tag(tag) else {
        return CkptLoadOutcome::Corrupt("etiqueta de checkpoint inválida".to_string());
    };
    let rel = format!("checkpoints/{}.json", clean_tag);
    let txt = match read_research_file_result(&rel) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return CkptLoadOutcome::NotFound,
        Err(e) => return CkptLoadOutcome::Corrupt(format!("error de lectura: {e}")),
    };
    match parse_pt_checkpoint_json(&txt, n_elem, matter_mode, m_rep) {
        Some(ck) => CkptLoadOutcome::Loaded(ck),
        None => CkptLoadOutcome::Corrupt("JSON de checkpoint corrupto o incompatible".to_string()),
    }
}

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
    s_cur: Vec<f64>,
    m_cur: Vec<f64>,
    r_cur: Vec<usize>,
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
    let PtAdaptiveConfig { n_elem, base_betas, zero_idx: _zero_idx_hint, sweeps, matter_mode, seed, ckpt_tag, resume } = cfg;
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
    let m_rep = sanitized_base.len();
    let mut betas = sanitized_base;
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
    #[cfg(target_arch = "wasm32")]
    let resumed = false;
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
                    betas = ck.betas.into_iter().map(|b| clamp_finite(b, -10.0, 10.0, 0.0)).collect();
                    if let Some(rs) = ck.rng_seed {
                        rng = SplitMix64::from_state(rs);
                    }
                    resumed = true;
                    (ck.perms, ck.spins)
                }
                CkptLoadOutcome::Corrupt(reason) => {
                    eprintln!(
                        "[via_b] ADVERTENCIA: --resume falló en checkpoint '{}' ({}); se conserva sin sobrescribir y se inicia corrida fresca.",
                        ckpt_tag.unwrap_or(""),
                        reason
                    );
                    PT_CHECKPOINT_IO_ERRORS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
    let zero_idx = betas
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);

    let mut s_cur = vec![0.0; m_rep];
    let mut m_cur = vec![0.0; m_rep];
    let mut r_cur = vec![0usize; m_rep];
    for r in 0..m_rep {
        let (sb, mt, nr) = if is_ising {
            eval_2order_with_ising(&perms[r], &spins[r])
        } else {
            eval_2order_fast_scratch(&perms[r], m_scalar, matter_mode > 0, &mut sc)
        };
        s_cur[r] = sb;
        m_cur[r] = mt;
        r_cur[r] = nr;
    }

    let mut ens = PtEnsemble {
        perms,
        spins,
        adj_cache: vec![None; m_rep],
        s_cur,
        m_cur,
        r_cur,
    };
    let moves_per_sweep = (n / 2).max(6);
    let do_sweep = |sw: usize,
                    betas_ref: &[f64],
                    ens: &mut PtEnsemble,
                    pair_tries: &mut [usize],
                    pair_accs: &mut [usize],
                    sc: &mut OrderEvalScratch,
                    rng: &mut SplitMix64| {
        for (r, &beta) in betas_ref.iter().enumerate().take(m_rep) {
            for _ in 0..moves_per_sweep {
                let a = rng.next_usize_bounded(n);
                let mut b = rng.next_usize_bounded(n - 1);
                if b >= a {
                    b += 1;
                }
                ens.perms[r].swap(a, b);
                let (sn, mn, rn) = if is_ising {
                    eval_2order_with_ising(&ens.perms[r], &ens.spins[r])
                } else {
                    eval_2order_fast_scratch(&ens.perms[r], m_scalar, matter_mode > 0, sc)
                };
                let dw = if is_ising {
                    beta * (sn - ens.s_cur[r]) - j_ising * (mn - ens.m_cur[r])
                } else {
                    beta * (sn - ens.s_cur[r]) - nf * (mn - ens.m_cur[r])
                };
                if dw >= 0.0 || rng.next_f64() < dw.exp() {
                    ens.s_cur[r] = sn;
                    ens.m_cur[r] = mn;
                    ens.r_cur[r] = rn;
                    if is_ising {
                        ens.adj_cache[r] = None;
                    }
                } else {
                    ens.perms[r].swap(a, b);
                }
            }
            if is_ising {
                ising_spin_sweep_fixed_order(&ens.perms[r], &mut ens.adj_cache[r], &mut ens.spins[r], &mut ens.m_cur[r], j_ising, rng);
            }
        }
        let mut r = sw % 2;
        while r + 1 < m_rep {
            let dw = (betas_ref[r + 1] - betas_ref[r]) * (ens.s_cur[r] - ens.s_cur[r + 1]);
            pair_tries[r] += 1;
            if dw >= 0.0 || rng.next_f64() < dw.exp() {
                ens.perms.swap(r, r + 1);
                ens.spins.swap(r, r + 1);
                ens.adj_cache.swap(r, r + 1);
                ens.s_cur.swap(r, r + 1);
                ens.m_cur.swap(r, r + 1);
                ens.r_cur.swap(r, r + 1);
                pair_accs[r] += 1;
            }
            r += 2;
        }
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
                do_sweep(sw, &betas, &mut ens, &mut w_tries, &mut w_accs, &mut sc, &mut rng);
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
    let mut sn_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut d_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut m_hist = vec![Vec::with_capacity(n_meas); m_rep];
    let mut pair_tries = vec![0usize; m_rep - 1];
    let mut pair_accs = vec![0usize; m_rep - 1];

    for sw in 0..(therm + n_meas) {
        do_sweep(sw, &betas, &mut ens, &mut pair_tries, &mut pair_accs, &mut sc, &mut rng);
        if sw >= therm {
            for r in 0..m_rep {
                s_hist[r].push(ens.s_cur[r]);
                sn_hist[r].push(ens.s_cur[r] / n as f64);
                d_hist[r].push(mm_dim_2d(2.0 * ens.r_cur[r] as f64 / pairs_tot));
                m_hist[r].push(ens.m_cur[r] / n as f64);
            }
        }
    }

    let mut replicas = Vec::with_capacity(m_rep);
    let (mut best_chi, mut best_beta_c) = (-1.0f64, 0.0);
    let (mut best_chi_main, mut best_beta_c_main) = (-1.0f64, 0.0);
    let mut binder_min_main = f64::INFINITY;
    for r in 0..m_rep {
        let tau = integrated_autocorr_time(&sn_hist[r]);
        let blk = ((2.0 * tau).ceil() as usize).clamp(2, 24);
        let (sm, se) = block_bootstrap_mean_err(&sn_hist[r], blk, 160, seed ^ (r as u64 * 131));
        let (dm, de) = block_bootstrap_mean_err(&d_hist[r], blk, 160, seed ^ (r as u64 * 997));
        let (chi, cv, binder) = susceptibility_cv_binder(&s_hist[r], betas[r], n);
        let mm = m_hist[r].iter().sum::<f64>() / m_hist[r].len().max(1) as f64;
        if betas[r] >= 0.0 && chi > best_chi {
            best_chi = chi;
            best_beta_c = betas[r];
        }
        if betas[r] >= 0.0 && betas[r] <= 0.35 {
            if chi > best_chi_main {
                best_chi_main = chi;
                best_beta_c_main = betas[r];
            }
            if binder < binder_min_main {
                binder_min_main = binder;
            }
        }
        replicas.push(PtReplicaResult {
            beta: betas[r],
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
    let tot_acc: usize = pair_accs.iter().sum();
    let tot_try: usize = pair_tries.iter().sum();
    let min_pair_swap = pair_accs
        .iter()
        .zip(&pair_tries)
        .map(|(&a, &t)| a as f64 / t.max(1) as f64)
        .fold(1.0f64, f64::min);

    let res = PtRunResult {
        n_elem: n,
        matter_mode,
        swap_acceptance: tot_acc as f64 / tot_try.max(1) as f64,
        min_pair_swap,
        beta_c_est: best_beta_c,
        chi_peak: best_chi,
        beta_c_main: best_beta_c_main,
        chi_peak_main: best_chi_main,
        binder_min_main: if binder_min_main.is_finite() { binder_min_main } else { 0.0 },
        beta_zero_idx: zero_idx,
        replicas,
    };

    #[cfg(not(target_arch = "wasm32"))]
    if !preserve_corrupt_ckpt {
        if let Some(tag) = ckpt_tag {
            save_pt_checkpoint(
                PtCheckpointMeta { tag, n_elem: n, matter_mode, sweeps, rng_seed: rng.state() },
                &betas,
                &ens.perms,
                &ens.spins,
                &res,
            );
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = ckpt_tag;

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

/// Versión extendida de `run_via_b_fss_suite` con reanudación explícita (`resume: bool`).
pub fn run_via_b_fss_suite_ex(
    sizes: &[usize],
    sweeps_per_size: &[usize],
    save_ckpt: bool,
    resume: bool,
) -> (Vec<PtRunResult>, Vec<FssModeFit>) {
    let modes = [0i32, 1, 2, -1];
    let mut tasks = Vec::with_capacity(sizes.len() * modes.len());
    for (si, &n) in sizes.iter().enumerate() {
        let sw = if sweeps_per_size.is_empty() {
            200
        } else {
            sweeps_per_size[si.min(sweeps_per_size.len() - 1)]
        };
        for &m in &modes {
            tasks.push((tasks.len(), n, m, sw));
        }
    }

    let runs: Vec<PtRunResult> = par_map(&tasks, |&(idx, n, m, sw)| {
        #[cfg(not(target_arch = "wasm32"))]
        let tag = if save_ckpt {
            let n_clamped = n.clamp(12, 96);
            Some(format!("via_b_N{}_m{}", n_clamped, if m < 0 { "ising".to_string() } else { m.to_string() }))
        } else {
            None
        };
        #[cfg(target_arch = "wasm32")]
        let tag: Option<String> = {
            let _ = (save_ckpt, resume);
            None
        };
        run_parallel_tempering_adaptive_ex(PtAdaptiveConfig {
            n_elem: n,
            base_betas: &VIA_B_BETAS_20,
            zero_idx: 4,
            sweeps: sw,
            matter_mode: m,
            seed: 0x19B0_2026 ^ (idx as u64 * 104729),
            ckpt_tag: tag.as_deref(),
            resume,
        })
    });

    let mut fits = Vec::with_capacity(modes.len());
    for &m in &modes {
        let mruns: Vec<&PtRunResult> = runs.iter().filter(|r| r.matter_mode == m).collect();
        let ln_n: Vec<f64> = mruns.iter().map(|r| (r.n_elem as f64).ln()).collect();
        let ln_chi: Vec<f64> = mruns.iter().map(|r| r.chi_peak_main.max(1e-6).ln()).collect();
        let inv_n: Vec<f64> = mruns.iter().map(|r| 1.0 / r.n_elem as f64).collect();
        let dmms: Vec<f64> = mruns.iter().map(|r| r.replicas[r.beta_zero_idx].dmm_mean).collect();
        let bcs: Vec<f64> = mruns.iter().map(|r| r.beta_c_main).collect();
        let (_, gamma_chi, r2_chi) = lin_fit_r2(&ln_n, &ln_chi);
        let (dmm_inf, dmm_slope, _) = lin_fit_r2(&inv_n, &dmms);
        let (beta_c_inf, _, _) = lin_fit_r2(&inv_n, &bcs);
        let min_swap_all_n = mruns.iter().map(|r| r.swap_acceptance).fold(1.0f64, f64::min);
        let binder_min_largest = mruns.last().map(|r| r.binder_min_main).unwrap_or(0.0);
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

/// Versión compacta para WASM / test de la Fase 19 (Vía B): 20 réplicas adaptativas sobre
/// N ∈ {16, 22, 28} × 4 modelos con ajuste explícito de tamaño finito (γ, d_∞, β_c(∞), swap_acc).
pub fn run_via_b_adaptive_fss_compact(sweeps: usize) -> Vec<f64> {
    let sw = sweeps.clamp(160, 600);
    let sizes = [16usize, 22, 28];
    let sws = [sw, sw, (sw * 4 / 5).max(150)];
    let (runs, fits) = run_via_b_fss_suite(&sizes, &sws, false);
    // Salida:
    // Cabecera (2): [n_fits (4), n_runs (12)]
    // 4 × FssModeFit (8 floats): [mode, gamma_chi, r2_chi, dmm_inf, dmm_slope, beta_c_inf, min_swap, binder_min_largest]
    // 12 × RunSummary (8 floats): [N, mode, swap_acc, min_pair_swap, beta_c_main, chi_peak_main, dmm_b0, dmm_b0_err]
    let mut out = vec![fits.len() as f64, runs.len() as f64];
    for f in &fits {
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
    for r in &runs {
        let r0 = &r.replicas[r.beta_zero_idx];
        out.extend_from_slice(&[
            r.n_elem as f64,
            r.matter_mode as f64,
            r.swap_acceptance,
            r.min_pair_swap,
            r.beta_c_main,
            r.chi_peak_main,
            r0.dmm_mean,
            r0.dmm_err,
        ]);
    }
    out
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
    if !m_scalar.is_finite() {
        return WlResult {
            n_elem: n,
            nf,
            m_scalar,
            beta_c_wl: f64::NAN,
            chi_peak_wl: f64::NAN,
            binder_min_wl: f64::NAN,
            latent_heat: f64::NAN,
            barrier_df: f64::NAN,
            dmm_b0: f64::NAN,
            visited_frac: 0.0,
        };
    }
    let m_scalar = m_scalar.clamp(-100.0, 100.0);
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

    let mut rng = SplitMix64::new(seed ^ ((n as u64) << 20) ^ ((nf as u64) * 0x9E37_79B9));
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
        if to_bin(s_cur).is_some() {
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
    let mut b_cur = to_bin(s_cur).unwrap_or_else(|| if s_cur < s_lo as f64 { 0 } else { n_bins - 1 });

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
            let (sn, mn, rn) = eval_2order_fast_scratch(&perm, m_scalar, need_mat, &mut sc);
            if let Some(bn) = to_bin(sn) {
                let dw = (g[b_cur] - g[bn]) - nf_f * (mn - m_cur);
                if dw >= 0.0 || rng.next_f64() < dw.exp() {
                    s_cur = sn;
                    m_cur = mn;
                    r_cur = rn;
                    b_cur = bn;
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
    //    Acumulamos un histograma EXACTO por valor entero de S_BD ∈ [s_lo, s_hi) para eliminar por
    //    completo el sesgo de reponderación intra-bin (desigualdad de Jensen) y la curtosis fija.
    let n_exact = (s_hi - s_lo).max(1) as usize;
    let mut exact_hist = vec![0u64; n_exact];
    let mut exact_d_sum = vec![0.0f64; n_exact];
    let mut bin_hist = vec![0u64; n_bins];
    let prod_steps = steps_per_stage.saturating_mul(14).max(20000);
    for _ in 0..prod_steps {
        let a = rng.next_usize_bounded(n);
        let mut b = rng.next_usize_bounded(n - 1);
        if b >= a {
            b += 1;
        }
        perm.swap(a, b);
        let (sn, mn, rn) = eval_2order_fast_scratch(&perm, m_scalar, need_mat, &mut sc);
        if let Some(bn) = to_bin(sn) {
            let dw = (g[b_cur] - g[bn]) - nf_f * (mn - m_cur);
            if dw >= 0.0 || rng.next_f64() < dw.exp() {
                s_cur = sn;
                m_cur = mn;
                r_cur = rn;
                b_cur = bn;
            } else {
                perm.swap(a, b);
            }
        } else {
            perm.swap(a, b);
        }
        bin_hist[b_cur] += 1;
        let s_int = s_cur.round() as i64;
        if s_int >= s_lo && s_int < s_hi {
            let si = (s_int - s_lo) as usize;
            exact_hist[si] += 1;
            exact_d_sum[si] += mm_dim_2d(2.0 * r_cur as f64 / pairs_tot);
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
    let mut beta_c = 0.0f64;
    let mut binder_min = f64::INFINITY;
    for step in 0..=175 {
        let beta = step as f64 * 0.002;
        let (mean_s_per_n, chi, b4, _, _, _, _) = eval_beta(beta);
        if chi > best_chi {
            best_chi = chi;
            beta_c = beta;
        }
        // Evitar la explosión artificial de curtosis cuando la cola cristalina se aplasta contra s_hi
        let mean_s = mean_s_per_n * n as f64;
        if mean_s >= s_lo as f64 + bin_w_f && mean_s <= s_hi as f64 - bin_w_f && b4 < binder_min {
            binder_min = b4;
        }
    }

    // 4. Calor latente Δs y barrera de energía libre ΔF en β_c (dos picos a ambos lados de ⟨S⟩_{β_c})
    let (mean_s_c, _, _, _, p_by_bin, max_lw_c, z_c) = eval_beta(beta_c);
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
    let (latent_heat, barrier_df) = if p_lo_pk > 1e-6 && p_hi_pk > 1e-6 && b_hi_pk > b_lo_pk + 1 {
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
    };

    WlResult {
        n_elem: n,
        nf,
        m_scalar,
        beta_c_wl: beta_c,
        chi_peak_wl: best_chi,
        binder_min_wl: if binder_min.is_finite() { binder_min } else { 0.0 },
        latent_heat,
        barrier_df,
        dmm_b0,
        visited_frac,
    }
}

/// Barrido en β = 0 de la masa escalar m ∈ {0,05; 0,25; 0,80; 2,00} (N_f = 1) y del número de
/// especies cuánticas N_f ∈ {0, 1, 2, 4, 8} (m = 0,80) mediante Metropolis directo en la fase plana
/// (donde τ_int ≈ 0,6, sin barreras metaestables!).
pub fn run_via_b_matter_mass_nf_sweep(n_elem: usize, sweeps: usize, seed: u64) -> Vec<[f64; 5]> {
    let n = n_elem.clamp(16, 48);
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
        let mut rng = SplitMix64::new(seed ^ ((idx as u64 + 1) * 0x9E37_79B9));
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize_bounded(i + 1);
            perm.swap(i, j);
        }
        let pairs_tot = (n * (n - 1)) as f64;
        let mut sc = OrderEvalScratch::new(n, nf > 0);
        let (_, mut m_cur, mut r_cur) = eval_2order_fast_scratch(&perm, ms, nf > 0, &mut sc);
        let therm = sweeps / 3;
        let moves = (n / 2).max(6);
        let mut d_hist = Vec::with_capacity(sweeps - therm);
        for sw in 0..sweeps {
            for _ in 0..moves {
                let a = rng.next_usize_bounded(n);
                let mut b = rng.next_usize_bounded(n - 1);
                if b >= a {
                    b += 1;
                }
                perm.swap(a, b);
                let (_, mn, rn) = eval_2order_fast_scratch(&perm, ms, nf > 0, &mut sc);
                let dw = -(nf as f64) * (mn - m_cur);
                if dw >= 0.0 || rng.next_f64() < dw.exp() {
                    m_cur = mn;
                    r_cur = rn;
                } else {
                    perm.swap(a, b);
                }
            }
            if sw >= therm {
                d_hist.push(mm_dim_2d(2.0 * r_cur as f64 / pairs_tot));
            }
        }
        let tau = integrated_autocorr_time(&d_hist);
        let blk = ((2.0 * tau).ceil() as usize).clamp(2, 20);
        let (dm, de) = block_bootstrap_mean_err(&d_hist, blk, 140, seed ^ (idx as u64 * 733));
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
    let mut rng = SplitMix64::new(seed ^ ((n as u64) << 18) ^ ((nf as u64) * 0x9E37_79B9));
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.next_usize_bounded(i + 1);
        perm.swap(i, j);
    }
    let pairs_tot = (n * (n - 1)) as f64;
    let mut sc = OrderEvalScratch::new(n, nf > 0);
    let (_, mut m_cur, mut r_cur) = eval_2order_fast_scratch(&perm, m_scalar, nf > 0, &mut sc);
    let therm = sweeps / 3;
    let moves = (n / 2).max(6);
    let mut d_hist = Vec::with_capacity(sweeps - therm);
    for sw in 0..sweeps {
        for _ in 0..moves {
            let a = rng.next_usize_bounded(n);
            let mut b = rng.next_usize_bounded(n - 1);
            if b >= a {
                b += 1;
            }
            perm.swap(a, b);
            let (_, mn, rn) = eval_2order_fast_scratch(&perm, m_scalar, nf > 0, &mut sc);
            let dw = -(nf as f64) * (mn - m_cur);
            if dw >= 0.0 || rng.next_f64() < dw.exp() {
                m_cur = mn;
                r_cur = rn;
            } else {
                perm.swap(a, b);
            }
        }
        if sw >= therm {
            d_hist.push(mm_dim_2d(2.0 * r_cur as f64 / pairs_tot));
        }
    }
    let tau = integrated_autocorr_time(&d_hist);
    let blk = ((2.0 * tau).ceil() as usize).clamp(2, 24);
    let (dm, de) = block_bootstrap_mean_err(&d_hist, blk, 160, seed ^ 0xBEEF);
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
        run_via_b_wang_landau_2d(n, nf, 0.8, st, 0x20B0_1111 ^ (i as u64 * 7919))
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

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 18 (Vía B): Parallel Tempering sobre conjuntos causales 2D acoplados a materia cuántica
    /// de Sorkin–Johnston (N_f = 0, 1, 2) e Ising sobre enlaces en dos tamaños (escalado finito,
    /// susceptibilidad χ_S, Binder, block bootstrap y τ_int de Madras–Sokal).
    pub fn via_b_causal_pt_scaling(&mut self, n_small: u32, n_large: u32, sweeps: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let (ns, nl, sw) = ((n_small as usize).clamp(14, 24), (n_large as usize).clamp(16, 28), (sweeps as usize).clamp(150, 600));
        #[cfg(not(target_arch = "wasm32"))]
        let (ns, nl, sw) = (n_small as usize, n_large as usize, (sweeps as usize).clamp(150, 2000));
        run_via_b_causal_pt_scaling(ns, nl, sw)
    }

    /// Fase 19 (Vía B): escalado de tamaño finito (FSS) con escalera adaptativa de 20 réplicas
    /// (Katzgraber–Trebst) en N ∈ {16, 22, 28} × 4 modelos de materia: ajusta χ_pico ∝ N^γ,
    /// extrapola d_MM(β=0, N → ∞) y β_c(∞), y mantiene alta tasa de intercambio de réplicas.
    pub fn via_b_adaptive_fss(&mut self, sweeps: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let sw = (sweeps as usize).clamp(120, 600);
        #[cfg(not(target_arch = "wasm32"))]
        let sw = sweeps as usize;
        run_via_b_adaptive_fss_compact(sw)
    }

    /// Fase 20 (Vía B — Wang–Landau multicanónico + barrido de masa m y N_f = 0..8):
    /// supera el cuello de botella sobre la barrera de primer orden midiendo β_c continuo, calor
    /// latente Δs y barrera de energía libre ΔF, y comprueba la estabilidad de d_MM en m → 0 y N_f = 8.
    pub fn via_b_wl_and_matter_sweep(&mut self, steps_per_stage: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let st = (steps_per_stage as usize).clamp(1200, 3600);
        #[cfg(not(target_arch = "wasm32"))]
        let st = steps_per_stage as usize;
        run_via_b_wl_and_matter_sweep(st)
    }
}
