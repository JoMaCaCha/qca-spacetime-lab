//! Diagonalización exacta en el sector neutro U(1)_A × U(1)_B (N_A = N_B = N_r / 2)
//! y extracción del polo infrarrojo ω_IR por espectro de Lanczos.

use crate::linalg::{diag_sym_tridiag, lanczos_real_ground, lanczos_real_tridiag};
use crate::rng::SplitMix64;
use std::f64::consts::PI;

// ================================================================== 1. Diagonalización exacta en sector (N_A, N_B)

/// Sector exacto U(1)_A × U(1)_B de una cadena escalonada de dos sabores de `n_rungs` peldaños
/// con N_A = N_B = n_rungs / 2 (base producto cartesiano compartida con diagonal eléctrica precalculada).
pub(super) struct Schwinger2fSector {
    n_rungs: usize,
    states: Vec<u16>,
    /// Lista de adyacencia de saltos nearest-neighbor dentro de cada especie (idéntica para A y B).
    hops: Vec<Vec<usize>>,
    /// Ocupaciones por peldaño de cada estado de 1 especie: occs[i][r] ∈ {0, 1}.
    occs: Vec<Vec<i8>>,
    /// Energía eléctrica adimensional precalculada Σ_{r=0}^{N_r-2} E_r² por estado (ia * d + ib).
    diag_e2: Vec<f64>,
}

impl Schwinger2fSector {
    pub(super) fn new(n_rungs: usize) -> Self {
        #[cfg(target_arch = "wasm32")]
        const MAX_EXACT_RUNGS: usize = 10;
        #[cfg(not(target_arch = "wasm32"))]
        const MAX_EXACT_RUNGS: usize = 12;
        if n_rungs == 0 || n_rungs > MAX_EXACT_RUNGS || !n_rungs.is_multiple_of(2) {
            return Schwinger2fSector {
                n_rungs: 0,
                states: Vec::new(),
                hops: Vec::new(),
                occs: Vec::new(),
                diag_e2: Vec::new(),
            };
        }
        let half = n_rungs / 2;
        let full = 1usize << n_rungs;
        let mut states = Vec::new();
        let mut idx_map = vec![-1i32; full];
        for (s, slot) in idx_map.iter_mut().enumerate() {
            if (s as u32).count_ones() as usize == half {
                *slot = states.len() as i32;
                states.push(s as u16);
            }
        }
        let d = states.len();
        let mut hops = vec![Vec::new(); d];
        let mut occs = vec![vec![0i8; n_rungs]; d];
        for (i, &st) in states.iter().enumerate() {
            for (r, occ) in occs[i].iter_mut().enumerate() {
                *occ = ((st >> r) & 1) as i8;
            }
            for r in 0..n_rungs.saturating_sub(1) {
                let b0 = (st >> r) & 1;
                let b1 = (st >> (r + 1)) & 1;
                if b0 != b1 {
                    let fl = (st ^ (1u16 << r) ^ (1u16 << (r + 1))) as usize;
                    hops[i].push(idx_map[fl] as usize);
                }
            }
        }
        // Precalcula la diagonal estática Σ E_r² una sola vez (evita recalcularla en cada matvec Lanczos).
        let Some(dim) = d.checked_mul(d) else {
            return Schwinger2fSector {
                n_rungs: 0,
                states: Vec::new(),
                hops: Vec::new(),
                occs: Vec::new(),
                diag_e2: Vec::new(),
            };
        };
        let Some(mut diag_e2) = crate::util::try_alloc_vec(dim, 0.0f64) else {
            return Schwinger2fSector {
                n_rungs: 0,
                states: Vec::new(),
                hops: Vec::new(),
                occs: Vec::new(),
                diag_e2: Vec::new(),
            };
        };
        let links = n_rungs.saturating_sub(1);
        for (ia, na) in occs.iter().enumerate() {
            let row_base = ia * d;
            for (ib, nb) in occs.iter().enumerate() {
                let mut e_acc = 0i32;
                let mut e2_sum = 0i32;
                for r in 0..links {
                    e_acc += na[r] as i32 - nb[r] as i32;
                    e2_sum += e_acc * e_acc;
                }
                diag_e2[row_base + ib] = e2_sum as f64;
            }
        }
        Schwinger2fSector { n_rungs, states, hops, occs, diag_e2 }
    }

    #[inline(always)]
    fn dim(&self) -> usize {
        self.states.len().saturating_mul(self.states.len())
    }

    /// Aplica H_Schwinger-2f sobre un vector real usando `diag_e2` precalculado y SAXPY contiguo por especie:
    ///   H = (v_A/2) Σ (c†_{A,r} c_{A,r+1} + h.c.) + (v_B/2) Σ (c†_{B,r} c_{B,r+1} + h.c.)
    ///     + J Σ_{r=0}^{N_r-2} E_r²,   E_r = Σ_{j≤r} [n_{A,j} − n_{B,j}].
    fn matvec(&self, v: &[f64], out: &mut [f64], v_a: f64, v_b: f64, j_gauge: f64) {
        let d = self.states.len();
        let wa = 0.5 * v_a;
        let wb = 0.5 * v_b;
        // 1. Energía eléctrica exacta J Σ E_r² con cargas opuestas q_A = +1, q_B = −1
        if j_gauge != 0.0 {
            for ((dst, &e2), &val) in out.iter_mut().zip(&self.diag_e2).zip(v) {
                *dst = (j_gauge * e2) * val;
            }
        } else {
            out.fill(0.0);
        }

        // 2. Saltos especie A (cambia solo ia): suma contigua por fila (vectorizable)
        if wa != 0.0 {
            for (ia, ha) in self.hops.iter().enumerate() {
                let src = &v[ia * d..(ia + 1) * d];
                for &ia2 in ha {
                    let dst = &mut out[ia2 * d..(ia2 + 1) * d];
                    for (o, &s) in dst.iter_mut().zip(src) {
                        *o += wa * s;
                    }
                }
            }
        }

        // 3. Saltos especie B (cambia solo ib dentro de cada fila ia)
        if wb != 0.0 {
            for ia in 0..d {
                let row_base = ia * d;
                let src = &v[row_base..row_base + d];
                let dst = &mut out[row_base..row_base + d];
                for (ib, &val) in src.iter().enumerate() {
                    if val == 0.0 {
                        continue;
                    }
                    let wv = wb * val;
                    for &ib2 in &self.hops[ib] {
                        dst[ib2] += wv;
                    }
                }
            }
        }
    }
}

/// Estado fundamental exacto de Lanczos (DGKS 2-pasadas + reinicio) en el sector (N_A = N_r/2, N_B = N_r/2).
pub(super) fn lanczos_ground_2f(sec: &Schwinger2fSector, v_a: f64, v_b: f64, j_gauge: f64, kmax: usize) -> (f64, Vec<f64>) {
    let dim = sec.dim();
    if dim == 0 {
        return (0.0, Vec::new());
    }
    let mut rng = SplitMix64::new(0x18C0_5C41 ^ dim as u64);
    let v0: Vec<f64> = (0..dim).map(|_| rng.next_f64() - 0.5).collect();
    lanczos_real_ground(dim, &v0, kmax, |x, y| sec.matvec(x, y, v_a, v_b, j_gauge))
}

/// Parámetros de acoplamiento `(v_a, v_b, j_gauge)` del modelo de Schwinger de dos sabores.
#[derive(Clone, Copy)]
pub(super) struct Schwinger2fCouplings {
    pub(super) v_a: f64,
    pub(super) v_b: f64,
    pub(super) j_gauge: f64,
}

/// Polo infrarrojo exacto del operador de densidad de onda estacionaria más baja
/// O_mode = Σ_r cos(π(r+1)/(N_r+1)) · [w_a (n_{A,r}−½) + w_b (n_{B,r}−½)].
/// Para J = 0 (libre), ω / (2 sin(π/(2(N_r+1)))) devuelve v_A o v_B con precisión 10⁻¹³!
pub(super) fn lanczos_ir_pole_2f(
    sec: &Schwinger2fSector,
    e0: f64,
    gs0: &[f64],
    weights: [f64; 2],
    c: Schwinger2fCouplings,
) -> (f64, f64) {
    let [w_a, w_b] = weights;
    let Schwinger2fCouplings { v_a, v_b, j_gauge } = c;
    let nr = sec.n_rungs;
    let d = sec.states.len();
    let dim = sec.dim();
    let prof: Vec<f64> = (0..nr).map(|r| (PI * (r + 1) as f64 / (nr + 1) as f64).cos()).collect();
    let mut o_val = vec![0.0; d];
    for (i, ov) in o_val.iter_mut().enumerate() {
        let mut s = 0.0;
        for (&pr, &nr_occ) in prof.iter().zip(&sec.occs[i]) {
            s += pr * (nr_occ as f64 - 0.5);
        }
        *ov = s;
    }

    let mut v0 = vec![0.0; dim];
    for (ia, &oav) in o_val.iter().enumerate().take(d) {
        let fa = w_a * oav;
        let base = ia * d;
        for ((dst, &obv), &g) in v0[base..base + d].iter_mut().zip(&o_val[..d]).zip(&gs0[base..base + d]) {
            *dst = (fa + w_b * obv) * g;
        }
    }
    // Proyectamos fuera del estado fundamental para medir solo excitaciones ω > 0
    let ov0: f64 = v0.iter().zip(gs0).map(|(x, y)| x * y).sum();
    for (vi, &gi) in v0.iter_mut().zip(gs0) {
        *vi -= ov0 * gi;
    }
    let n0 = v0.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
    for x in &mut v0 {
        *x /= n0;
    }

    let k_lim = 48usize.min(dim).max(1);
    let (alphas, betas, _) = lanczos_real_tridiag(&v0, k_lim, |x, y| sec.matvec(x, y, v_a, v_b, j_gauge));
    let (evals, vecs) = diag_sym_tridiag(&alphas, &betas);
    let m = evals.len().min(vecs.len());
    let mut poles: Vec<(f64, f64)> = (0..m)
        .filter_map(|k| {
            let y0 = *vecs[k].first()?;
            Some((evals[k] - e0, y0 * y0))
        })
        .filter(|&(wx, p)| wx > 1e-5 && p > 1e-4)
        .collect();
    poles.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Primer cúmulo infrarrojo con peso apreciable ≥ 8 %
    let mut clusters: Vec<(f64, f64)> = Vec::new();
    for &(wx, p) in &poles {
        if let Some(last) = clusters.last_mut() {
            if (wx - last.0).abs() <= 0.05 {
                let pn = last.1 + p;
                last.0 = (last.0 * last.1 + wx * p) / pn;
                last.1 = pn;
                continue;
            }
        }
        clusters.push((wx, p));
    }
    let omega_ir = clusters
        .iter()
        .find(|&&(_, p)| p >= 0.08)
        .or_else(|| clusters.iter().max_by(|a, b| a.1.total_cmp(&b.1)))
        .map(|&(wx, _)| wx)
        .unwrap_or(0.0);
    let q_scale = 2.0 * (PI / (2.0 * (nr + 1) as f64)).sin();
    (omega_ir / q_scale, omega_ir)
}

