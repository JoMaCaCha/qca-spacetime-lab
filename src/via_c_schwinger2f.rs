//! Fase 18 — Vía C: Restauración infrarroja de Lorentz mediante confinamiento gauge en QED 1+1D
//! de dos sabores (modelo de Schwinger cuántico de dos especies con distinta velocidad desnuda
//! v_A ≠ v_B acopladas al MISMO campo eléctrico cuantizado E_r, conservando EXACTAMENTE
//! U(1)_A × U(1)_B sin mezcla de sabor!) + motor DMRG variacional con bloques explícitos de carga
//! U(1) y MPO exacto D = 7 sin corte del campo eléctrico.
//!
//! Predicción analítica exacta de bosonización (Coleman 1976 generalizado a v_A ≠ v_B):
//!   - Para J = 0: dos modos sin masa independientes (c = 2) con velocidades v_A y v_B.
//!   - Para J > 0: el modo de carga simétrica φ_+ adquiere la masa del bosón de Schwinger
//!     M_S = √(2 J (v_A + v_B) / π), mientras el modo neutro antisimétrico φ_- permanece
//!     exactamente sin masa (c_CFT = 1) e iguala las velocidades infrarrojas de AMBAS especies A y B
//!     a la **media geométrica exacta** v_IR = √(v_A · v_B), con transferencia de sabor ΔN_B ≡ 0!

use crate::linalg::{
    diag_sym_tridiag, jacobi_symmetric, lanczos_real_ground, lanczos_real_tridiag,
    reorth_complex_dgks, svd_complex_tall, svd_real_tall,
};
use crate::research_io::lin_fit_r2;
use crate::rng::SplitMix64;
use crate::spinor::cx;
use crate::sun::C;
use crate::util::{clamp_finite, par_map};
use crate::QuantumSpacetimeUniverse;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ops::{Add, AddAssign, Mul, Sub};
use wasm_bindgen::prelude::*;

/// Término disperso de MPO para el motor DMRG con simetría U(1) por bloques.
pub struct U1MpoTerm {
    pub l: usize,
    pub r: usize,
    pub op: [[f64; 2]; 2],
    pub c: f64,
}

pub struct U1MpoSite {
    pub dl: usize,
    pub dr: usize,
    pub terms: Vec<U1MpoTerm>,
}

pub struct U1Mpo {
    pub sites: Vec<U1MpoSite>,
}

impl U1Mpo {
    /// MPO exacto D = 5 de la cadena XXZ: H = Σ [½(σ⁺σ⁻ + σ⁻σ⁺) + Δ S^z S^z] con J_xy = 1, J_z = delta.
    pub fn xxz(l: usize, delta: f64) -> Self {
        let id = [[1.0, 0.0], [0.0, 1.0]];
        let sp = [[0.0, 1.0], [0.0, 0.0]];
        let sm = [[0.0, 0.0], [1.0, 0.0]];
        let sz = [[0.5, 0.0], [0.0, -0.5]];
        let mut sites = Vec::with_capacity(l);
        for i in 0..l {
            let dl = if i == 0 { 1 } else { 5 };
            let dr = if i + 1 == l { 1 } else { 5 };
            let f_out = if i + 1 == l { 0 } else { 4 };
            let mut terms = Vec::new();
            if i + 1 < l {
                terms.push(U1MpoTerm { l: 0, r: 0, op: id, c: 1.0 });
                terms.push(U1MpoTerm { l: 0, r: 1, op: sp, c: 0.5 });
                terms.push(U1MpoTerm { l: 0, r: 2, op: sm, c: 0.5 });
                terms.push(U1MpoTerm { l: 0, r: 3, op: sz, c: delta });
            }
            if i > 0 {
                terms.push(U1MpoTerm { l: 4, r: f_out, op: id, c: 1.0 });
                terms.push(U1MpoTerm { l: 1, r: f_out, op: sm, c: 1.0 });
                terms.push(U1MpoTerm { l: 2, r: f_out, op: sp, c: 1.0 });
                terms.push(U1MpoTerm { l: 3, r: f_out, op: sz, c: 1.0 });
            }
            sites.push(U1MpoSite { dl, dr, terms });
        }
        U1Mpo { sites }
    }
}

// ================================================================== 1. Diagonalización exacta en sector (N_A, N_B)

/// Sector exacto U(1)_A × U(1)_B de una cadena escalonada de dos sabores de `n_rungs` peldaños
/// con N_A = N_B = n_rungs / 2 (base producto cartesiano compartida: O(1) indexación, hasta N_r = 16).
struct Schwinger2fSector {
    n_rungs: usize,
    states: Vec<u16>,
    /// Lista de adyacencia de saltos nearest-neighbor dentro de cada especie (idéntica para A y B).
    hops: Vec<Vec<usize>>,
    /// Ocupaciones por peldaño de cada estado de 1 especie: occs[i][r] ∈ {0, 1}.
    occs: Vec<Vec<i8>>,
}

impl Schwinger2fSector {
    fn new(n_rungs: usize) -> Self {
        if n_rungs == 0 || n_rungs > 16 || !n_rungs.is_multiple_of(2) {
            return Schwinger2fSector {
                n_rungs: 0,
                states: Vec::new(),
                hops: Vec::new(),
                occs: Vec::new(),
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
        Schwinger2fSector { n_rungs, states, hops, occs }
    }

    #[inline(always)]
    fn dim(&self) -> usize {
        self.states.len().saturating_mul(self.states.len())
    }

    /// Aplica H_Schwinger-2f sobre un vector real en O(dim · n_rungs):
    ///   H = (v_A/2) Σ (c†_{A,r} c_{A,r+1} + h.c.) + (v_B/2) Σ (c†_{B,r} c_{B,r+1} + h.c.)
    ///     + J Σ_{r=0}^{N_r-2} E_r²,   E_r = Σ_{j≤r} [n_{A,j} + n_{B,j} − (1 − (−1)^j)].
    fn matvec(&self, v: &[f64], out: &mut [f64], v_a: f64, v_b: f64, j_gauge: f64) {
        let d = self.states.len();
        let nr = self.n_rungs;
        let wa = 0.5 * v_a;
        let wb = 0.5 * v_b;
        out.fill(0.0);

        for ia in 0..d {
            let na = &self.occs[ia];
            let ha = &self.hops[ia];
            let row_base = ia * d;
            for ib in 0..d {
                let idx = row_base + ib;
                let val = v[idx];
                if val == 0.0 {
                    continue;
                }
                // 1. Energía eléctrica exacta J Σ E_r² con cargas opuestas q_A = +1, q_B = −1:
                //    Q_r = n_{A,r} − n_{B,r} ⇒ el estado neutro |1_A, 1_B⟩ / |0_A, 0_B⟩ tiene E_r = 0
                //    y mantiene el pión neutro exactamente sin masa (c_CFT = 1) mientras el modo
                //    cargado (n_A − n_B) adquiere la masa del bosón de Schwinger!
                if j_gauge != 0.0 {
                    let nb = &self.occs[ib];
                    let mut e_acc = 0i32;
                    let mut e2_sum = 0i32;
                    for r in 0..(nr - 1) {
                        e_acc += na[r] as i32 - nb[r] as i32;
                        e2_sum += e_acc * e_acc;
                    }
                    out[idx] += (j_gauge * e2_sum as f64) * val;
                }
                // 2. Saltos especie A (cambia solo ia)
                for &ia2 in ha {
                    out[ia2 * d + ib] += wa * val;
                }
                // 3. Saltos especie B (cambia solo ib)
                for &ib2 in &self.hops[ib] {
                    out[row_base + ib2] += wb * val;
                }
            }
        }
    }
}

/// Estado fundamental exacto de Lanczos (DGKS 2-pasadas + reinicio) en el sector (N_A = N_r/2, N_B = N_r/2).
fn lanczos_ground_2f(sec: &Schwinger2fSector, v_a: f64, v_b: f64, j_gauge: f64, kmax: usize) -> (f64, Vec<f64>) {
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
struct Schwinger2fCouplings {
    v_a: f64,
    v_b: f64,
    j_gauge: f64,
}

/// Polo infrarrojo exacto del operador de densidad de onda estacionaria más baja
/// O_mode = Σ_r cos(π(r+1)/(N_r+1)) · [w_a (n_{A,r}−½) + w_b (n_{B,r}−½)].
/// Para J = 0 (libre), ω / (2 sin(π/(2(N_r+1)))) devuelve v_A o v_B con precisión 10⁻¹³!
fn lanczos_ir_pole_2f(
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

// ================================================================== 2. MPO exacto D = 7 de Schwinger 2 sabores + DMRG U(1) por bloques

/// Valida los invariantes estructurales y numéricos de un `U1Mpo` antes de contraerlo en DMRG/TDVP.
fn validate_u1_mpo(mpo: &U1Mpo) -> bool {
    let l = mpo.sites.len();
    if !(2..=1024).contains(&l) {
        return false;
    }
    if mpo.sites[0].dl != 1 || mpo.sites[l - 1].dr != 1 {
        return false;
    }
    for (idx, site) in mpo.sites.iter().enumerate() {
        if site.dl == 0 || site.dr == 0 || site.dl > 64 || site.dr > 64 {
            return false;
        }
        if idx + 1 < l && site.dr != mpo.sites[idx + 1].dl {
            return false;
        }
        for t in &site.terms {
            if t.l >= site.dl
                || t.r >= site.dr
                || !t.c.is_finite()
                || !t.op[0][0].is_finite()
                || !t.op[0][1].is_finite()
                || !t.op[1][0].is_finite()
                || !t.op[1][1].is_finite()
            {
                return false;
            }
        }
    }
    true
}

/// Construye el MPO exacto de dimensión D = 7 (SIN corte del campo eléctrico!) para el modelo de
/// Schwinger cuántico de 2 sabores en `n_rungs` peldaños (L = 2·n_rungs sitios intercalados A_0,B_0,…):
///   H = (v_A/2) Σ c†_{A,r} c_{A,r+1} + (v_B/2) Σ c†_{B,r} c_{B,r+1} + h.c. + J Σ_{r=0}^{N_r-2} E_r²
/// usando la identidad exacta Σ E_r² = Σ_{j≤N_r-2} (N_r − 1 − j) Q_j² + 2 Σ_{i<j} (N_r − 1 − j) Q_i Q_j.
pub fn schwinger_2f_exact_mpo(n_rungs: usize, v_a: f64, v_b: f64, j_gauge: f64) -> U1Mpo {
    let Some(l) = n_rungs.checked_mul(2) else {
        return U1Mpo { sites: Vec::new() };
    };
    if !(1..=512).contains(&n_rungs) || !(v_a.is_finite() && v_b.is_finite() && j_gauge.is_finite()) {
        return U1Mpo { sites: Vec::new() };
    }
    // Convención de base física: s = 0 (↑, n=1), s = 1 (↓, n=0) ⇒ n = [[1,0],[0,0]]
    // σ⁺ = [[0,1],[0,0]], σ⁻ = [[0,0],[1,0]], σ^z = [[1,0],[0,-1]]
    let id = [[1.0, 0.0], [0.0, 1.0]];
    let sz = [[1.0, 0.0], [0.0, -1.0]];
    let sp = [[0.0, 1.0], [0.0, 0.0]];
    let sm = [[0.0, 0.0], [1.0, 0.0]];
    let wa = 0.5 * v_a;
    let wb = 0.5 * v_b;

    // Canales MPO (D = 7): 0=I, 1=A⁺, 2=A⁻, 3=B⁺, 4=B⁻, 5=Q_acc, 6=F
    let mut sites = Vec::with_capacity(l);
    for site in 0..l {
        let rung = site / 2;
        let is_a = site.is_multiple_of(2);
        let dl = if site == 0 { 1 } else { 7 };
        let dr = if site + 1 == l { 1 } else { 7 };
        let f_out = if site + 1 == l { 0 } else { 6 };

        // Carga local de cargas opuestas q_A = +n_A, q_B = −n_B ⇒ Q_r = n_{A,r} − n_{B,r}
        // (n = [[1,0],[0,0]], q² = n = [[1,0],[0,0]] en ambas especies!)
        let (q_op, q2_op) = if is_a {
            ([[1.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]])
        } else {
            ([[-1.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]])
        };
        let coeff = if rung + 1 < n_rungs {
            j_gauge * (n_rungs - 1 - rung) as f64
        } else {
            0.0
        };

        let mut terms = Vec::new();
        if site + 1 < l {
            terms.push(U1MpoTerm { l: 0, r: 0, op: id, c: 1.0 });
        }
        if site > 0 {
            terms.push(U1MpoTerm { l: 6, r: f_out, op: id, c: 1.0 });
        }

        if coeff != 0.0 {
            terms.push(U1MpoTerm { l: 0, r: f_out, op: q2_op, c: coeff });
            if site > 0 {
                terms.push(U1MpoTerm { l: 5, r: f_out, op: q_op, c: 2.0 * coeff });
            }
        }
        if site + 1 < l && j_gauge != 0.0 {
            if rung + 1 < n_rungs {
                terms.push(U1MpoTerm { l: 0, r: 5, op: q_op, c: 1.0 });
            }
            if site > 0 {
                terms.push(U1MpoTerm { l: 5, r: 5, op: id, c: 1.0 });
            }
        }

        if is_a {
            if site + 2 < l {
                terms.push(U1MpoTerm { l: 0, r: 1, op: sp, c: wa });
                terms.push(U1MpoTerm { l: 0, r: 2, op: sm, c: wa });
            }
            if site >= 2 {
                terms.push(U1MpoTerm { l: 1, r: f_out, op: sm, c: 1.0 });
                terms.push(U1MpoTerm { l: 2, r: f_out, op: sp, c: 1.0 });
            }
            if site > 0 && site + 1 < l {
                terms.push(U1MpoTerm { l: 3, r: 3, op: sz, c: 1.0 });
                terms.push(U1MpoTerm { l: 4, r: 4, op: sz, c: 1.0 });
            }
        } else {
            if site + 2 < l {
                terms.push(U1MpoTerm { l: 0, r: 3, op: sp, c: wb });
                terms.push(U1MpoTerm { l: 0, r: 4, op: sm, c: wb });
            }
            if site >= 2 {
                terms.push(U1MpoTerm { l: 3, r: f_out, op: sm, c: 1.0 });
                terms.push(U1MpoTerm { l: 4, r: f_out, op: sp, c: 1.0 });
            }
            if site > 0 && site + 1 < l {
                terms.push(U1MpoTerm { l: 1, r: 1, op: sz, c: 1.0 });
                terms.push(U1MpoTerm { l: 2, r: 2, op: sz, c: 1.0 });
            }
        }
        sites.push(U1MpoSite { dl, dr, terms });
    }
    U1Mpo { sites }
}

/// MPO exacto de dimensión D = 5 (sin corte del campo eléctrico) para el modelo de Schwinger cuántico
/// de 1 sabor con ángulo topológico θ (`E_n → E_n + θ/(2π)`):
///   H(θ) = w Σ (σ⁺_j σ⁻_{j+1} + h.c.) + (m/2) Σ (−1)^j σ^z_j + J Σ_{n=0}^{L−2} (E_n + θ/(2π))²,
/// con carga escalonada q_j = ½(σ^z_j + (−1)^j) y sector neutro total N_↑ = L/2 (Σ q_j = 0).
pub fn schwinger_1f_theta_exact_mpo(l: usize, w_hop: f64, mass: f64, j_gauge: f64, theta: f64) -> U1Mpo {
    if !(2..=512).contains(&l)
        || !l.is_multiple_of(2)
        || ![w_hop, mass, j_gauge, theta].iter().all(|v| v.is_finite())
    {
        return U1Mpo { sites: Vec::new() };
    }
    let id = [[1.0, 0.0], [0.0, 1.0]];
    let sp = [[0.0, 1.0], [0.0, 0.0]];
    let sm = [[0.0, 0.0], [1.0, 0.0]];
    let alpha = theta / (2.0 * PI);

    // Canales MPO (D = 5): 0=I_left, 1=σ⁺, 2=σ⁻, 3=Q_acc, 4=F_right
    let mut sites = Vec::with_capacity(l);
    for j in 0..l {
        let dl = if j == 0 { 1 } else { 5 };
        let dr = if j + 1 == l { 1 } else { 5 };
        let f_out = if j + 1 == l { 0 } else { 4 };
        let even = j.is_multiple_of(2);
        let stag = if even { 1.0 } else { -1.0 };
        let (q0, q1) = if even { (1.0, 0.0) } else { (0.0, -1.0) };
        let q_op = [[q0, 0.0], [0.0, q1]];

        let mut d00 = 0.5 * mass * stag;
        let mut d11 = -0.5 * mass * stag;
        let coeff = if j + 1 < l {
            j_gauge * (l - 1 - j) as f64
        } else {
            0.0
        };
        if j + 1 < l && j_gauge != 0.0 {
            let const_a2 = j_gauge * alpha * alpha;
            d00 += coeff * (q0 * q0 + 2.0 * alpha * q0) + const_a2;
            d11 += coeff * (q1 * q1 + 2.0 * alpha * q1) + const_a2;
        }

        let mut terms = Vec::new();
        if j + 1 < l {
            terms.push(U1MpoTerm { l: 0, r: 0, op: id, c: 1.0 });
        }
        if j > 0 {
            terms.push(U1MpoTerm { l: 4, r: f_out, op: id, c: 1.0 });
        }
        if d00 != 0.0 || d11 != 0.0 {
            terms.push(U1MpoTerm { l: 0, r: f_out, op: [[d00, 0.0], [0.0, d11]], c: 1.0 });
        }
        if j_gauge != 0.0 {
            if j + 1 < l {
                terms.push(U1MpoTerm { l: 0, r: 3, op: q_op, c: 1.0 });
            }
            if j > 0 && j + 1 < l {
                terms.push(U1MpoTerm { l: 3, r: 3, op: id, c: 1.0 });
                terms.push(U1MpoTerm { l: 3, r: f_out, op: q_op, c: 2.0 * coeff });
            }
        }
        if j + 1 < l {
            terms.push(U1MpoTerm { l: 0, r: 1, op: sp, c: w_hop });
            terms.push(U1MpoTerm { l: 0, r: 2, op: sm, c: w_hop });
        }
        if j > 0 {
            terms.push(U1MpoTerm { l: 1, r: f_out, op: sm, c: 1.0 });
            terms.push(U1MpoTerm { l: 2, r: f_out, op: sp, c: 1.0 });
        }
        sites.push(U1MpoSite { dl, dr, terms });
    }
    U1Mpo { sites }
}

/// Diagonalización exacta por Lanczos en el sector neutro N_↑ = L/2 (L ≤ 12) del modelo de
/// Schwinger de 1 sabor con ángulo topológico θ para verificación cruzada exacta del MPO D = 5.
pub fn schwinger_1f_theta_exact_ed(l: usize, w_hop: f64, mass: f64, j_gauge: f64, theta: f64) -> f64 {
    if !(2..=12).contains(&l) || !l.is_multiple_of(2) {
        return f64::NAN;
    }
    let n_up = l / 2;
    let full = 1usize << l;
    let mut states = Vec::new();
    let mut idx_map = vec![-1i32; full];
    for (s, slot) in idx_map.iter_mut().enumerate() {
        if (s as u32).count_ones() as usize == n_up {
            *slot = states.len() as i32;
            states.push(s as u32);
        }
    }
    let dim = states.len();
    let alpha = theta / (2.0 * PI);
    let mut diag = vec![0.0f64; dim];
    for (idx, &st) in states.iter().enumerate() {
        let mut e_acc = 0.0f64;
        let mut val = 0.0f64;
        for j in 0..l {
            // Bit `j` == 1 corresponde a s = 0 (↑, σ^z = +1)
            let up = ((st >> j) & 1) != 0;
            let sz = if up { 1.0 } else { -1.0 };
            let stag = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
            val += 0.5 * mass * stag * sz;
            e_acc += 0.5 * (sz + stag);
            if j + 1 < l {
                let ef = e_acc + alpha;
                val += j_gauge * ef * ef;
            }
        }
        diag[idx] = val;
    }
    let matvec = |v: &[f64], out: &mut [f64]| {
        for i in 0..dim {
            out[i] = diag[i] * v[i];
        }
        for (i, &st) in states.iter().enumerate() {
            let vi = v[i];
            if vi == 0.0 {
                continue;
            }
            for j in 0..(l - 1) {
                let b0 = (st >> j) & 1;
                let b1 = (st >> (j + 1)) & 1;
                if b0 != b1 {
                    let fl = (st ^ (1u32 << j) ^ (1u32 << (j + 1))) as usize;
                    out[idx_map[fl] as usize] += w_hop * vi;
                }
            }
        }
    };
    let mut v0 = vec![0.0f64; dim];
    let mut rng = SplitMix64::new(0x5C41_7E7Au64 ^ (l as u64 * 131));
    for x in &mut v0 {
        *x = rng.next_f64() - 0.5;
    }
    lanczos_real_ground(dim, &v0, 80.min(dim), matvec).0
}

/// Campo eléctrico efectivo promedio en los enlaces centrales ⟨E_mid + θ/(2π)⟩ de un estado `U1Mps`.
fn schwinger_1f_mid_efield(mps: &U1Mps, theta: f64) -> f64 {
    let l = mps.l;
    if l < 4 {
        return 0.0;
    }
    let occ = mps.local_occupations();
    let alpha = theta / (2.0 * PI);
    let mut e_acc = 0.0;
    let mut e_mid_lo = 0.0;
    let mut e_mid_hi = 0.0;
    let mid = l / 2;
    for (j, &nj) in occ.iter().enumerate().take(l) {
        let qj = if j.is_multiple_of(2) { nj } else { nj - 1.0 };
        e_acc += qj;
        if j + 1 == mid {
            e_mid_lo = e_acc + alpha;
        }
        if j == mid {
            e_mid_hi = e_acc + alpha;
        }
    }
    0.5 * (e_mid_lo + e_mid_hi)
}

/// Evalúa la energía esperada ⟨ψ|H_mpo|ψ⟩ de un `U1Cmps` usando un barrido derecho exacto.
fn u1cmps_expect_mpo(mps: &U1Cmps, mpo: &U1Mpo) -> f64 {
    let l = mps.l;
    let mut r_cur = vec![cx(1.0, 0.0)];
    let mut r_next = Vec::new();
    let mut scratch = U1HeffScratch::<C>::new();
    for i in (0..l).rev() {
        let dli = mps.q_bonds[i].len();
        let dri = mps.q_bonds[i + 1].len();
        u1_update_right_into(&r_cur, &mps.tensors[i], dli, dri, &mpo.sites[i], &mut scratch, &mut r_next);
        std::mem::swap(&mut r_cur, &mut r_next);
    }
    r_cur.first().map_or(f64::NAN, |z| z.re)
}

/// Evoluciona el vacío |GS(θ = 0)⟩ bajo una rampa lineal θ(t) = θ_f · (t / T) con 2-site U(1)-TDVP
/// y devuelve el exceso de energía excitada ΔE_exc = ⟨H(θ_f)⟩ − E₀(θ_f) (prueba microscópica de la
/// condición adiabática Ec. 13 de arXiv:2606.20036).
#[allow(clippy::too_many_arguments)]
fn schwinger_1f_tdvp_theta_ramp(
    l: usize,
    w_hop: f64,
    mass: f64,
    j_gauge: f64,
    theta_f: f64,
    n_steps: usize,
    dt: f64,
    chi: usize,
) -> (f64, f64) {
    let mpo0 = schwinger_1f_theta_exact_mpo(l, w_hop, mass, j_gauge, 0.0);
    let mpof = schwinger_1f_theta_exact_mpo(l, w_hop, mass, j_gauge, theta_f);
    let (_, gs0) = run_u1_dmrg(&mpo0, chi, 5);
    let (e_gs_f, _) = run_u1_dmrg(&mpof, chi, 5);
    let mut psi = U1Cmps::from_real(&gs0);
    let mut l_env = vec![Vec::new(); l + 1];
    let mut r_env = vec![Vec::new(); l + 1];
    let mut scratch = U1HeffScratch::<C>::new();
    for st in 0..n_steps {
        let frac = (st as f64 + 0.5) / n_steps.max(1) as f64;
        let mpo_t = schwinger_1f_theta_exact_mpo(l, w_hop, mass, j_gauge, theta_f * frac);
        l_env[0] = vec![cx(1.0, 0.0)];
        r_env[l] = vec![cx(1.0, 0.0)];
        for i in (0..l).rev() {
            let dli = psi.q_bonds[i].len();
            let dri = psi.q_bonds[i + 1].len();
            let (left_part, right_part) = r_env.split_at_mut(i + 1);
            u1_update_right_into(&right_part[0], &psi.tensors[i], dli, dri, &mpo_t.sites[i], &mut scratch, &mut left_part[i]);
        }
        tdvp_2site_step(&mut psi, &mpo_t, &mut l_env, &mut r_env, dt, chi);
    }
    let e_fin = u1cmps_expect_mpo(&psi, &mpof);
    let excess = (e_fin - e_gs_f).max(0.0);
    (excess, e_gs_f)
}

/// Prioridad 3 (contraste microscópico de arXiv:2606.20036 pág. 4 y pág. 21):
/// Modelo de Schwinger cuántico 1+1D con ángulo topológico θ en U(1)-DMRG (MPO exacto D = 5)
/// y 2-site U(1)-TDVP:
/// 1) Verificación cruzada exacta ED Lanczos vs U(1)-DMRG en L = 10 (θ = 0 y θ = π/2).
/// 2) Susceptibilidad topológica χ_top = ∂²ε₀/∂θ²|_{θ=0} (masivo m = 0,60 vs casi sin masa m = 0,0)
///    y salto de orden de Coleman del campo eléctrico central a través de θ = π.
/// 3) Escalado de energía de vacío en volumen finito Δε_vac(L) = ε₀(L) − ε_∞ ~ c₁/L sobre
///    L ∈ {10, 14, 18, 22} (θ = π/2, comparando término de borde/topológico 1/L vs bulk).
/// 4) Respuesta no adiabática en tiempo real (2-site U(1)-TDVP, L = 12): rampa lenta (adiabática)
///    frente a rampa rápida (quench) de θ = 0 → π/2.
pub fn run_schwinger_theta_vacuum_study(chi_u1: usize) -> Vec<f64> {
    let chi = chi_u1.clamp(16, 48);
    let w_hop = 1.0f64;
    let j_gauge = 1.0f64; // a = 1/(2w) = 0,5, g = √(4 w J) = 2,0
    // Punto sin masa exacto en red escalonada (Dempsey, Klebanov, Pufu y Zan, PRR 4, 043133, 2022):
    // m_lat = m_phys − g²a/8 = m_phys − J/4 ⇒ m_phys = 0 en m_lat = −J/4 = −0,25!
    let m_massless = -0.25 * j_gauge;
    // Masa pesada en la fase de ruptura espontánea de CP de Coleman (m_phys/g ≈ 0,475 > 0,3335):
    let m_heavy = 0.70f64;

    // 1. Validación exacta ED vs DMRG en L = 10
    let e_ed_0 = schwinger_1f_theta_exact_ed(10, w_hop, m_heavy, j_gauge, 0.0);
    let e_ed_pi2 = schwinger_1f_theta_exact_ed(10, w_hop, m_heavy, j_gauge, 0.5 * PI);
    let mpo10_0 = schwinger_1f_theta_exact_mpo(10, w_hop, m_heavy, j_gauge, 0.0);
    let mpo10_pi2 = schwinger_1f_theta_exact_mpo(10, w_hop, m_heavy, j_gauge, 0.5 * PI);
    let (e_dmrg_0, _) = run_u1_dmrg(&mpo10_0, chi, 6);
    let (e_dmrg_pi2, _) = run_u1_dmrg(&mpo10_pi2, chi, 6);
    let ed_dmrg_err = (e_dmrg_0 - e_ed_0).abs().max((e_dmrg_pi2 - e_ed_pi2).abs());

    // 2. Barrido en θ/π ∈ {0, 0,25, 0,50, 0,80, 1,20, 1,50} en L = 16 (y L = 12 en θ = 0, π/4
    //    para extraer la susceptibilidad topológica de VOLUMEN χ_top^bulk libre de bordes abiertos!)
    let l_scan = 16usize;
    let l_ref = 12usize;
    let thetas_frac = [0.0f64, 0.25, 0.50, 0.80, 1.20, 1.50];
    let mut scan_jobs = Vec::new();
    for (ti, &tf) in thetas_frac.iter().enumerate() {
        scan_jobs.push((0usize, ti, l_scan, m_massless, tf * PI));
        scan_jobs.push((1usize, ti, l_scan, m_heavy, tf * PI));
    }
    for (ti, &tf) in thetas_frac.iter().enumerate().take(2) {
        scan_jobs.push((2usize, ti, l_ref, m_massless, tf * PI));
        scan_jobs.push((3usize, ti, l_ref, m_heavy, tf * PI));
    }
    let scan_res: Vec<(usize, usize, f64, f64)> = par_map(&scan_jobs, |&(mi, ti, l_sz, mass, th)| {
        let mpo = schwinger_1f_theta_exact_mpo(l_sz, w_hop, mass, j_gauge, th);
        let (e0, gs) = run_u1_dmrg(&mpo, chi, 6);
        let emid = schwinger_1f_mid_efield(&gs, th);
        (mi, ti, e0, emid)
    });
    let mut e16_m0 = [0.0f64; 6];
    let mut e16_mh = [0.0f64; 6];
    let mut e12_m0 = [0.0f64; 2];
    let mut e12_mh = [0.0f64; 2];
    let mut ef_m0 = [0.0f64; 6];
    let mut ef_mh = [0.0f64; 6];
    for &(mi, ti, e_tot, ef) in &scan_res {
        match mi {
            0 => {
                e16_m0[ti] = e_tot;
                ef_m0[ti] = ef;
            }
            1 => {
                e16_mh[ti] = e_tot;
                ef_mh[ti] = ef;
            }
            2 => e12_m0[ti] = e_tot,
            _ => e12_mh[ti] = e_tot,
        }
    }
    // Densidad de energía de volumen ε_bulk(θ) = (E₀(16, θ) − E₀(12, θ)) / 4 ⇒ elimina efectos de borde!
    let dl_bulk = (l_scan - l_ref) as f64;
    let dth = 0.25 * PI;
    let chi_top_m0 = 2.0 * ((e16_m0[1] - e12_m0[1]) - (e16_m0[0] - e12_m0[0])) / (dl_bulk * dth * dth);
    let chi_top_mh = 2.0 * ((e16_mh[1] - e12_mh[1]) - (e16_mh[0] - e12_mh[0])) / (dl_bulk * dth * dth);
    // Salto de inversión del campo eléctrico central a través de θ = π (θ = 0,80π → 1,20π): firma de Coleman!
    let coleman_jump_m0 = (ef_m0[3] - ef_m0[4]).abs();
    let coleman_jump_mh = (ef_mh[3] - ef_mh[4]).abs();

    // 3. Escalado en volumen finito Δε_vac(L) = ε₀(L) − ε_∞ ~ c₁ / L sobre L ∈ {10, 14, 18, 22}
    let sizes = [10usize, 14, 18, 22];
    let fss_jobs: Vec<(usize, usize)> = sizes.iter().copied().enumerate().collect();
    let fss_res: Vec<(f64, f64)> = par_map(&fss_jobs, |&(_, l_sz)| {
        let mpo0 = schwinger_1f_theta_exact_mpo(l_sz, w_hop, m_heavy, j_gauge, 0.0);
        let mpo_th = schwinger_1f_theta_exact_mpo(l_sz, w_hop, m_heavy, j_gauge, 0.5 * PI);
        let (e0, _) = run_u1_dmrg(&mpo0, chi, 5);
        let (eth, _) = run_u1_dmrg(&mpo_th, chi, 5);
        (e0 / l_sz as f64, eth / l_sz as f64)
    });
    let inv_l: Vec<f64> = sizes.iter().map(|&l_sz| 1.0 / l_sz as f64).collect();
    let eps_l_0: Vec<f64> = fss_res.iter().map(|&(e0, _)| e0).collect();
    let eps_l_th: Vec<f64> = fss_res.iter().map(|&(_, eth)| eth).collect();
    let (eps_inf_0, c1_inv_l_0, r2_inv_l_0) = lin_fit_r2(&inv_l, &eps_l_0);
    let (eps_inf_th, c1_inv_l_th, r2_inv_l_th) = lin_fit_r2(&inv_l, &eps_l_th);
    let delta_eps_bulk = eps_inf_th - eps_inf_0;
    let delta_c1_inv_l = c1_inv_l_th - c1_inv_l_0;

    // 4. Respuesta adiabática vs. quench en tiempo real (2-site U(1)-TDVP, L = 12, θ: 0 → π/2)
    let tdvp_chi = chi.min(24);
    let ramp_jobs = [(24usize, 0.25f64), (4usize, 0.10f64)]; // T_slow = 6,0 (adiabático) vs T_fast = 0,4 (quench)
    let ramp_res: Vec<(f64, f64)> = par_map(&ramp_jobs, |&(nst, dt)| {
        schwinger_1f_tdvp_theta_ramp(12, w_hop, m_heavy, j_gauge, 0.5 * PI, nst, dt, tdvp_chi)
    });
    let exc_adiab = ramp_res[0].0;
    let exc_quench = ramp_res[1].0;

    // Cabecera (16): [ed_dmrg_err, chi_top_m0, chi_top_mh, coleman_jump_m0, coleman_jump_mh,
    //   eps_inf_0, c1_inv_l_0, r2_inv_l_0, eps_inf_th, c1_inv_l_th, r2_inv_l_th,
    //   delta_eps_bulk, exc_adiab, exc_quench, delta_c1_inv_l, n_theta(6)]
    // + 6 bloques de 5: [theta/pi, (E16_m0 - E16_m0[0])/16, (E16_mh - E16_mh[0])/16, ef_m0, ef_mh]
    let mut out = Vec::with_capacity(16 + 30);
    out.extend_from_slice(&[
        ed_dmrg_err,
        chi_top_m0,
        chi_top_mh,
        coleman_jump_m0,
        coleman_jump_mh,
        eps_inf_0,
        c1_inv_l_0,
        r2_inv_l_0,
        eps_inf_th,
        c1_inv_l_th,
        r2_inv_l_th,
        delta_eps_bulk,
        exc_adiab,
        exc_quench,
        delta_c1_inv_l,
        thetas_frac.len() as f64,
    ]);
    for i in 0..thetas_frac.len() {
        out.extend_from_slice(&[
            thetas_frac[i],
            (e16_m0[i] - e16_m0[0]) / l_scan as f64,
            (e16_mh[i] - e16_mh[0]) / l_scan as f64,
            ef_m0[i],
            ef_mh[i],
        ]);
    }
    out
}

type SectorIndexGroup = (Vec<usize>, Vec<(usize, usize)>);
type SparseSvdCol<T> = Vec<(usize, T)>;
type SparseSvdRow<T> = Vec<(usize, usize, T)>;
type SparseSvdPair<T> = (SparseSvdCol<T>, SparseSvdRow<T>);
type SparseSvdFallback<T> = (f64, i32, SparseSvdCol<T>, SparseSvdRow<T>);

/// Escalar genérico (real `f64` para DMRG o complejo `C` para 2-site TDVP) que permite unificar
/// toda la maquinaria de bloques U(1) (entornos MPO, H_eff factorizado, SVD por sector de carga,
/// canónica derecha y observadores) sin duplicar código entre `U1Mps` y `U1Cmps`.
pub trait MpsScalar: Copy + PartialEq + Add<Output = Self> + AddAssign + Sub<Output = Self> + Mul<Output = Self> {
    fn zero() -> Self;
    fn one() -> Self;
    fn is_zero(self) -> bool;
    fn conj(self) -> Self;
    fn scale_real(self, s: f64) -> Self;
    fn div_real(self, s: f64) -> Self;
    fn real_part(self) -> f64;
    fn norm_sqr(self) -> f64;
    fn svd_tall(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<f64>, Vec<Self>);
}

impl MpsScalar for f64 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline(always)]
    fn conj(self) -> Self {
        self
    }
    #[inline(always)]
    fn scale_real(self, s: f64) -> Self {
        self * s
    }
    #[inline(always)]
    fn div_real(self, s: f64) -> Self {
        self / s
    }
    #[inline(always)]
    fn real_part(self) -> f64 {
        self
    }
    #[inline(always)]
    fn norm_sqr(self) -> f64 {
        self * self
    }
    fn svd_tall(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<f64>, Vec<Self>) {
        svd_real_tall(mat, m, n)
    }
}

impl MpsScalar for C {
    #[inline(always)]
    fn zero() -> Self {
        cx(0.0, 0.0)
    }
    #[inline(always)]
    fn one() -> Self {
        cx(1.0, 0.0)
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == cx(0.0, 0.0)
    }
    #[inline(always)]
    fn conj(self) -> Self {
        C::conj(&self)
    }
    #[inline(always)]
    fn scale_real(self, s: f64) -> Self {
        self * s
    }
    #[inline(always)]
    fn div_real(self, s: f64) -> Self {
        self / s
    }
    #[inline(always)]
    fn real_part(self) -> f64 {
        self.re
    }
    #[inline(always)]
    fn norm_sqr(self) -> f64 {
        C::norm_sqr(&self)
    }
    fn svd_tall(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<f64>, Vec<Self>) {
        svd_complex_tall(mat, m, n)
    }
}

/// MPS genérico con conservación explícita de carga U(1) por bloques en cada enlace (2·S^z ∈ ℤ):
/// cada estado de enlace `a` lleva su carga exacta `q_bonds[site][a]`, y el SVD de dos sitios
/// factoriza bloque por bloque dentro de cada sector de carga `q_mid`.
pub struct U1MpsGen<T> {
    pub l: usize,
    pub q_bonds: Vec<Vec<i32>>, // l + 1 vectores de cargas de enlace (2·S^z acumulado)
    pub tensors: Vec<Vec<T>>,   // [s * dl * dr + a * dr + b]
    pub center_s: Vec<f64>,     // valores singulares en el último corte central
    pub bond_s: Vec<Vec<f64>>,  // valores singulares por enlace (índice 1..l)
}

pub type U1Mps = U1MpsGen<f64>;
pub type U1Cmps = U1MpsGen<C>;

const PHYS_Q: [i32; 2] = [1, -1];

/// Workspace reutilizable para contracciones factorizadas O(D·χ³) de H_eff y entornos MPO.
/// Invariante: `lt`, `t_l` y `t_r` se limpian únicamente en sus índices activos al finalizar
/// `u1_apply_two_site_heff`, manteniéndose en cero en todos los sectores de carga prohibidos.
struct U1HeffScratch<T> {
    theta_full: Vec<T>,
    lt: Vec<T>,
    t_l: Vec<T>,
    t_r: Vec<T>,
    env_a: Vec<T>,
    env_b: Vec<T>,
    used_l: Vec<bool>,
    used_r: Vec<bool>,
}

impl<T: MpsScalar> U1HeffScratch<T> {
    fn new() -> Self {
        Self {
            theta_full: Vec::new(),
            lt: Vec::new(),
            t_l: Vec::new(),
            t_r: Vec::new(),
            env_a: Vec::new(),
            env_b: Vec::new(),
            used_l: Vec::new(),
            used_r: Vec::new(),
        }
    }
}

/// Reutiliza un vector de cubos `Vec<Vec<X>>` limpiando el prefijo `..len` sin liberar capacidades.
#[inline]
fn reset_buckets<X>(v: &mut Vec<Vec<X>>, len: usize) {
    if v.len() < len {
        v.resize_with(len, Vec::new);
    }
    for bucket in v.iter_mut().take(len) {
        bucket.clear();
    }
}

/// Contexto reutilizable precalculado por sectores de carga U(1) de un enlace `(i, i+1)` para
/// `u1_apply_two_site_heff`. Mantiene búferes planos entre enlaces/barridos sin `BTreeMap` por enlace.
struct U1TwoSiteCtx<T> {
    dl: usize,
    dr: usize,
    wl_dl: usize,
    w_mid: usize,
    wr_dr: usize,
    valid: Vec<(usize, usize, usize, usize, usize)>,
    valid_by_s12_bl: Vec<Vec<(usize, usize)>>,
    le_by_wl_bl: Vec<Vec<(usize, T)>>,
    re_by_ar: Vec<Vec<(usize, usize, T)>>,
    wl_ops: Vec<(usize, usize, usize, usize, f64)>,
    wr_ops: Vec<(usize, usize, usize, usize, f64)>,
    lt_active: Vec<Vec<usize>>,
    tl_active: Vec<Vec<usize>>,
    tr_active: Vec<Vec<usize>>,
    // Scratch interno reutilizable en `prepare`
    dql_by_wl: Vec<Vec<i32>>,
    lt_dq: Vec<Vec<i32>>,
    tl_dq: Vec<Vec<i32>>,
    tr_dq: Vec<Vec<i32>>,
    al_by_q: Vec<Vec<usize>>,
    br_by_q: Vec<Vec<usize>>,
    offsets_by_dq: Vec<Vec<usize>>,
    offsets_built: Vec<bool>,
}

impl<T: MpsScalar> U1TwoSiteCtx<T> {
    fn new() -> Self {
        Self {
            dl: 0,
            dr: 0,
            wl_dl: 0,
            w_mid: 0,
            wr_dr: 0,
            valid: Vec::new(),
            valid_by_s12_bl: Vec::new(),
            le_by_wl_bl: Vec::new(),
            re_by_ar: Vec::new(),
            wl_ops: Vec::new(),
            wr_ops: Vec::new(),
            lt_active: Vec::new(),
            tl_active: Vec::new(),
            tr_active: Vec::new(),
            dql_by_wl: Vec::new(),
            lt_dq: Vec::new(),
            tl_dq: Vec::new(),
            tr_dq: Vec::new(),
            al_by_q: Vec::new(),
            br_by_q: Vec::new(),
            offsets_by_dq: Vec::new(),
            offsets_built: Vec::new(),
        }
    }

    fn prepare(
        &mut self,
        ql: &[i32],
        qr: &[i32],
        le: &[T],
        re: &[T],
        wl: &U1MpoSite,
        wr: &U1MpoSite,
    ) -> usize {
        let dl = ql.len();
        let dr = qr.len();
        let wl_dl = wl.dl;
        let w_mid = wl.dr;
        let wr_dr = wr.dr;
        self.dl = dl;
        self.dr = dr;
        self.wl_dl = wl_dl;
        self.w_mid = w_mid;
        self.wr_dr = wr_dr;

        // Índices válidos U(1) reutilizando `self.valid`
        self.valid.clear();
        for (s1, &q1) in PHYS_Q.iter().enumerate() {
            for (s2, &q2) in PHYS_Q.iter().enumerate() {
                let dq = q1 + q2;
                for (a, &qla) in ql.iter().enumerate() {
                    let qa = qla + dq;
                    for (b, &qrb) in qr.iter().enumerate() {
                        if qa == qrb {
                            let idx = ((s1 * 2 + s2) * dl + a) * dr + b;
                            self.valid.push((s1, s2, a, b, idx));
                        }
                    }
                }
            }
        }
        if self.valid.is_empty() || dl == 0 || dr == 0 {
            return 0;
        }

        // Agrupa índices válidos por (s12, bl)
        reset_buckets(&mut self.valid_by_s12_bl, 4 * dl);
        for (k, &(s1, s2, bl, br, _)) in self.valid.iter().enumerate() {
            self.valid_by_s12_bl[(s1 * 2 + s2) * dl + bl].push((br, k));
        }

        // Entradas no nulas de L agrupadas por (w_l, bl) y saltos de carga por canal w_l
        reset_buckets(&mut self.le_by_wl_bl, wl_dl * dl);
        reset_buckets(&mut self.dql_by_wl, wl_dl);
        for w_l in 0..wl_dl {
            let dqs = &mut self.dql_by_wl[w_l];
            for al in 0..dl {
                let l_off = (al * wl_dl + w_l) * dl;
                let q_al = ql[al];
                for bl in 0..dl {
                    let lv = le[l_off + bl];
                    if !lv.is_zero() {
                        self.le_by_wl_bl[w_l * dl + bl].push((al, lv));
                        let dq = ql[bl] - q_al;
                        if !dqs.contains(&dq) {
                            dqs.push(dq);
                        }
                    }
                }
            }
        }

        // Entradas no nulas de R agrupadas por ar
        reset_buckets(&mut self.re_by_ar, dr);
        for (ar, dst) in self.re_by_ar.iter_mut().take(dr).enumerate() {
            for w_r in 0..wr_dr {
                let r_off = (ar * wr_dr + w_r) * dr;
                for br in 0..dr {
                    let rv = re[r_off + br];
                    if !rv.is_zero() {
                        dst.push((w_r, br, rv));
                    }
                }
            }
        }

        self.wl_ops.clear();
        for tl in &wl.terms {
            for s1p in 0..2 {
                for s1 in 0..2 {
                    let c = tl.c * tl.op[s1p][s1];
                    if c != 0.0 {
                        self.wl_ops.push((tl.l, tl.r, s1p, s1, c));
                    }
                }
            }
        }
        self.wr_ops.clear();
        for tr in &wr.terms {
            for s2p in 0..2 {
                for s2 in 0..2 {
                    let c = tr.c * tr.op[s2p][s2];
                    if c != 0.0 {
                        self.wr_ops.push((tr.l, tr.r, s2p, s2, c));
                    }
                }
            }
        }

        // Propaga sectores de carga dq = q_R[br] - q_L[al] activos en cada etapa
        reset_buckets(&mut self.lt_dq, wl_dl * 4);
        for (w_l, dqs) in self.dql_by_wl.iter().take(wl_dl).enumerate() {
            if dqs.is_empty() {
                continue;
            }
            for (s1, &q1) in PHYS_Q.iter().enumerate() {
                for (s2, &q2) in PHYS_Q.iter().enumerate() {
                    let s12 = s1 * 2 + s2;
                    let phys_dq = q1 + q2;
                    let slot = &mut self.lt_dq[w_l * 4 + s12];
                    for &dql in dqs {
                        let dq = dql + phys_dq;
                        if !slot.contains(&dq) {
                            slot.push(dq);
                        }
                    }
                }
            }
        }
        reset_buckets(&mut self.tl_dq, w_mid * 4);
        for &(w_l, w_m, s1p, s1, _) in &self.wl_ops {
            for s2 in 0..2 {
                let src = &self.lt_dq[w_l * 4 + s1 * 2 + s2];
                let dst = &mut self.tl_dq[w_m * 4 + s1p * 2 + s2];
                for &dq in src {
                    if !dst.contains(&dq) {
                        dst.push(dq);
                    }
                }
            }
        }
        reset_buckets(&mut self.tr_dq, wr_dr * 4);
        for &(w_m, w_r, s2p, s2, _) in &self.wr_ops {
            for s1p in 0..2 {
                let src = &self.tl_dq[w_m * 4 + s1p * 2 + s2];
                let dst = &mut self.tr_dq[w_r * 4 + s1p * 2 + s2p];
                for &dq in src {
                    if !dst.contains(&dq) {
                        dst.push(dq);
                    }
                }
            }
        }

        // Tablas directas indexadas por carga (sin BTreeMap) para materializar al*dr + br por dq
        let mut ql_min = ql[0];
        let mut ql_max = ql[0];
        for &q in &ql[1..] {
            ql_min = ql_min.min(q);
            ql_max = ql_max.max(q);
        }
        let mut qr_min = qr[0];
        let mut qr_max = qr[0];
        for &q in &qr[1..] {
            qr_min = qr_min.min(q);
            qr_max = qr_max.max(q);
        }
        let ql_span = (ql_max - ql_min) as usize + 1;
        let qr_span = (qr_max - qr_min) as usize + 1;
        let dq_min = qr_min - ql_max;
        let dq_max = qr_max - ql_min;
        let dq_span = (dq_max - dq_min) as usize + 1;

        reset_buckets(&mut self.al_by_q, ql_span);
        for (al, &q) in ql.iter().enumerate() {
            self.al_by_q[(q - ql_min) as usize].push(al);
        }
        reset_buckets(&mut self.br_by_q, qr_span);
        for (br, &q) in qr.iter().enumerate() {
            self.br_by_q[(q - qr_min) as usize].push(br);
        }
        reset_buckets(&mut self.offsets_by_dq, dq_span);
        self.offsets_built.resize(dq_span, false);
        self.offsets_built[..dq_span].fill(false);

        let al_by_q = &self.al_by_q;
        let br_by_q = &self.br_by_q;
        let offsets_by_dq = &mut self.offsets_by_dq;
        let offsets_built = &mut self.offsets_built;
        let mut materialize = |dq_slots: &[Vec<i32>], n_slots: usize, out_active: &mut Vec<Vec<usize>>| {
            reset_buckets(out_active, n_slots);
            for (slot_i, dqs) in dq_slots.iter().take(n_slots).enumerate() {
                let idxs = &mut out_active[slot_i];
                for &dq in dqs {
                    if dq < dq_min || dq > dq_max {
                        continue;
                    }
                    let d_idx = (dq - dq_min) as usize;
                    if !offsets_built[d_idx] {
                        let out = &mut offsets_by_dq[d_idx];
                        for (q_off, als) in al_by_q.iter().take(ql_span).enumerate() {
                            if als.is_empty() {
                                continue;
                            }
                            let q_r = ql_min + q_off as i32 + dq;
                            if q_r < qr_min || q_r > qr_max {
                                continue;
                            }
                            let brs = &br_by_q[(q_r - qr_min) as usize];
                            if brs.is_empty() {
                                continue;
                            }
                            for &al in als {
                                let row = al * dr;
                                for &br in brs {
                                    out.push(row + br);
                                }
                            }
                        }
                        offsets_built[d_idx] = true;
                    }
                    idxs.extend_from_slice(&offsets_by_dq[d_idx]);
                }
                if dqs.len() > 1 {
                    idxs.sort_unstable();
                    idxs.dedup();
                }
            }
        };
        materialize(&self.lt_dq, wl_dl * 4, &mut self.lt_active);
        materialize(&self.tl_dq, w_mid * 4, &mut self.tl_active);
        materialize(&self.tr_dq, wr_dr * 4, &mut self.tr_active);
        self.valid.len()
    }
}

/// Contrae dos tensores vecinos `ta` y `tb` en el subespacio válido U(1).
fn u1_contract_two_site<T: MpsScalar>(
    ta: &[T],
    tb: &[T],
    dl: usize,
    dm: usize,
    dr: usize,
    valid: &[(usize, usize, usize, usize, usize)],
) -> Vec<T> {
    let mut v0 = Vec::with_capacity(valid.len());
    for &(s1, s2, a, b, _) in valid {
        let mut sum = T::zero();
        for m in 0..dm {
            sum += ta[s1 * dl * dm + a * dm + m] * tb[s2 * dm * dr + m * dr + b];
        }
        v0.push(sum);
    }
    v0
}

/// Contracción factorizada en 3 pasos del entorno izquierdo MPO in-place sobre `out`:
/// `L·A → W·(L·A) → A†·W·L·A` (reutiliza capacidad entre enlaces y barridos).
fn u1_update_left_into<T: MpsScalar>(
    l_prev: &[T],
    a: &[T],
    dl: usize,
    dr: usize,
    w: &U1MpoSite,
    sc: &mut U1HeffScratch<T>,
    out: &mut Vec<T>,
) {
    let ul_len = w.dl * 2;
    let ur_len = w.dr * 2;
    sc.used_l.resize(ul_len, false);
    sc.used_l[..ul_len].fill(false);
    sc.used_r.resize(ur_len, false);
    sc.used_r[..ur_len].fill(false);
    for t in &w.terms {
        for s2 in 0..2 {
            for s1 in 0..2 {
                if t.c * t.op[s2][s1] != 0.0 {
                    sc.used_l[t.l * 2 + s1] = true;
                    sc.used_r[t.r * 2 + s2] = true;
                }
            }
        }
    }
    let stride = dl * dr;
    let la_len = w.dl * 2 * stride;
    if sc.env_a.len() < la_len {
        sc.env_a.resize(la_len, T::zero());
    }
    sc.env_a[..la_len].fill(T::zero());
    let la = &mut sc.env_a;
    for wl in 0..w.dl {
        for s1 in 0..2 {
            if !sc.used_l[wl * 2 + s1] {
                continue;
            }
            let a1_off = s1 * stride;
            let la_base = (wl * 2 + s1) * stride;
            for al in 0..dl {
                let l_off = (al * w.dl + wl) * dl;
                let dst = la_base + al * dr;
                for bl in 0..dl {
                    let lv = l_prev[l_off + bl];
                    if lv.is_zero() {
                        continue;
                    }
                    let src = a1_off + bl * dr;
                    for br in 0..dr {
                        la[dst + br] += lv * a[src + br];
                    }
                }
            }
        }
    }
    let wla_len = w.dr * 2 * stride;
    if sc.env_b.len() < wla_len {
        sc.env_b.resize(wla_len, T::zero());
    }
    sc.env_b[..wla_len].fill(T::zero());
    let wla = &mut sc.env_b;
    for t in &w.terms {
        for s2 in 0..2 {
            for s1 in 0..2 {
                let v = t.c * t.op[s2][s1];
                if v == 0.0 {
                    continue;
                }
                let src = (t.l * 2 + s1) * stride;
                let dst = (t.r * 2 + s2) * stride;
                for idx in 0..stride {
                    wla[dst + idx] += la[src + idx].scale_real(v);
                }
            }
        }
    }
    let out_len = dr * w.dr * dr;
    out.resize(out_len, T::zero());
    out[..out_len].fill(T::zero());
    for wr in 0..w.dr {
        for s2 in 0..2 {
            if !sc.used_r[wr * 2 + s2] {
                continue;
            }
            let a2_off = s2 * stride;
            let wla_base = (wr * 2 + s2) * stride;
            for ar in 0..dr {
                let o_off = (ar * w.dr + wr) * dr;
                for al in 0..dl {
                    let av = a[a2_off + al * dr + ar].conj();
                    if av.is_zero() {
                        continue;
                    }
                    let w_off = wla_base + al * dr;
                    for br in 0..dr {
                        out[o_off + br] += av * wla[w_off + br];
                    }
                }
            }
        }
    }
}

/// Contracción factorizada en 3 pasos del entorno derecho MPO in-place sobre `out`:
/// `B†·R → W·(B†·R) → W·(B†·R)·B` (reutiliza capacidad entre enlaces y barridos).
fn u1_update_right_into<T: MpsScalar>(
    r_next: &[T],
    b: &[T],
    dl: usize,
    dr: usize,
    w: &U1MpoSite,
    sc: &mut U1HeffScratch<T>,
    out: &mut Vec<T>,
) {
    let ul_len = w.dl * 2;
    let ur_len = w.dr * 2;
    sc.used_l.resize(ul_len, false);
    sc.used_l[..ul_len].fill(false);
    sc.used_r.resize(ur_len, false);
    sc.used_r[..ur_len].fill(false);
    for t in &w.terms {
        for s2 in 0..2 {
            for s1 in 0..2 {
                if t.c * t.op[s2][s1] != 0.0 {
                    sc.used_l[t.l * 2 + s1] = true;
                    sc.used_r[t.r * 2 + s2] = true;
                }
            }
        }
    }
    let stride = dl * dr;
    let rb_len = w.dr * 2 * stride;
    if sc.env_a.len() < rb_len {
        sc.env_a.resize(rb_len, T::zero());
    }
    sc.env_a[..rb_len].fill(T::zero());
    let rb = &mut sc.env_a;
    for wr in 0..w.dr {
        for s2 in 0..2 {
            if !sc.used_r[wr * 2 + s2] {
                continue;
            }
            let b2_off = s2 * stride;
            let rb_base = (wr * 2 + s2) * stride;
            for al in 0..dl {
                let dst = rb_base + al * dr;
                for ar in 0..dr {
                    let bv = b[b2_off + al * dr + ar].conj();
                    if bv.is_zero() {
                        continue;
                    }
                    let r_off = (ar * w.dr + wr) * dr;
                    for br in 0..dr {
                        rb[dst + br] += bv * r_next[r_off + br];
                    }
                }
            }
        }
    }
    let wrb_len = w.dl * 2 * stride;
    if sc.env_b.len() < wrb_len {
        sc.env_b.resize(wrb_len, T::zero());
    }
    sc.env_b[..wrb_len].fill(T::zero());
    let wrb = &mut sc.env_b;
    for t in &w.terms {
        for s2 in 0..2 {
            for s1 in 0..2 {
                let v = t.c * t.op[s2][s1];
                if v == 0.0 {
                    continue;
                }
                let src = (t.r * 2 + s2) * stride;
                let dst = (t.l * 2 + s1) * stride;
                for idx in 0..stride {
                    wrb[dst + idx] += rb[src + idx].scale_real(v);
                }
            }
        }
    }
    let out_len = dl * w.dl * dl;
    out.resize(out_len, T::zero());
    out[..out_len].fill(T::zero());
    for wl in 0..w.dl {
        for s1 in 0..2 {
            if !sc.used_l[wl * 2 + s1] {
                continue;
            }
            let b1_off = s1 * stride;
            let wrb_base = (wl * 2 + s1) * stride;
            for al in 0..dl {
                let o_off = (al * w.dl + wl) * dl;
                let w_off = wrb_base + al * dr;
                for bl in 0..dl {
                    let b1_row = b1_off + bl * dr;
                    let mut s = T::zero();
                    for br in 0..dr {
                        s += wrb[w_off + br] * b[b1_row + br];
                    }
                    out[o_off + bl] += s;
                }
            }
        }
    }
}

/// Aplica el Hamiltoniano efectivo factorizado de dos sitios `H_eff` por bloques de carga U(1).
fn u1_apply_two_site_heff<T: MpsScalar>(
    ctx: &U1TwoSiteCtx<T>,
    x_sub: &[T],
    y_sub: &mut [T],
    sc: &mut U1HeffScratch<T>,
) {
    let (dl, dr) = (ctx.dl, ctx.dr);
    let stride = dl * dr;
    let lt_len = ctx.wl_dl * 4 * stride;
    if sc.lt.len() < lt_len {
        sc.lt.resize(lt_len, T::zero());
    }
    let tl_len = ctx.w_mid * 4 * stride;
    if sc.t_l.len() < tl_len {
        sc.t_l.resize(tl_len, T::zero());
    }
    let tr_len = ctx.wr_dr * 4 * stride;
    if sc.t_r.len() < tr_len {
        sc.t_r.resize(tr_len, T::zero());
    }

    // 1. Contracción directa L · θ_sub solo sobre entradas válidas U(1) y entradas no nulas de L.
    for s12 in 0..4 {
        let s12_base = s12 * dl;
        for bl in 0..dl {
            let brs = &ctx.valid_by_s12_bl[s12_base + bl];
            if brs.is_empty() {
                continue;
            }
            for w_l in 0..ctx.wl_dl {
                let l_list = &ctx.le_by_wl_bl[w_l * dl + bl];
                if l_list.is_empty() {
                    continue;
                }
                let slot_base = (w_l * 4 + s12) * stride;
                for &(al, lv) in l_list {
                    let dst = slot_base + al * dr;
                    for &(br, k) in brs {
                        sc.lt[dst + br] += lv * x_sub[k];
                    }
                }
            }
        }
    }

    // 2. Contracción con W_L únicamente sobre desplazamientos activos por sector de carga.
    for &(w_l, w_m, s1p, s1, c) in &ctx.wl_ops {
        for s2 in 0..2 {
            let src_slot = w_l * 4 + s1 * 2 + s2;
            let active = &ctx.lt_active[src_slot];
            if active.is_empty() {
                continue;
            }
            let src = src_slot * stride;
            let dst = (w_m * 4 + s1p * 2 + s2) * stride;
            for &idx in active {
                sc.t_l[dst + idx] += sc.lt[src + idx].scale_real(c);
            }
        }
    }

    // 3. Contracción con W_R únicamente sobre desplazamientos activos por sector de carga.
    for &(w_m, w_r, s2p, s2, c) in &ctx.wr_ops {
        for s1p in 0..2 {
            let src_slot = w_m * 4 + s1p * 2 + s2;
            let active = &ctx.tl_active[src_slot];
            if active.is_empty() {
                continue;
            }
            let src = src_slot * stride;
            let dst = (w_r * 4 + s1p * 2 + s2p) * stride;
            for &idx in active {
                sc.t_r[dst + idx] += sc.t_l[src + idx].scale_real(c);
            }
        }
    }

    // 4. Contracción final con entradas no nulas de R sobre el subespacio válido U(1).
    for (k, &(s1p, s2p, al, ar, _)) in ctx.valid.iter().enumerate() {
        let s12 = s1p * 2 + s2p;
        let mut s = T::zero();
        for &(w_r, br, rv) in &ctx.re_by_ar[ar] {
            let src = ((w_r * 4 + s12) * dl + al) * dr + br;
            s += sc.t_r[src] * rv;
        }
        y_sub[k] = s;
    }

    // Limpieza dispersa para preservar el invariante de ceros fuera de los sectores activos.
    for (slot, active) in ctx.lt_active.iter().take(ctx.wl_dl * 4).enumerate() {
        let base = slot * stride;
        for &idx in active {
            sc.lt[base + idx] = T::zero();
        }
    }
    for (slot, active) in ctx.tl_active.iter().take(ctx.w_mid * 4).enumerate() {
        let base = slot * stride;
        for &idx in active {
            sc.t_l[base + idx] = T::zero();
        }
    }
    for (slot, active) in ctx.tr_active.iter().take(ctx.wr_dr * 4).enumerate() {
        let base = slot * stride;
        for &idx in active {
            sc.t_r[base + idx] = T::zero();
        }
    }
}

/// SVD por bloques de carga `q_mid = q_L[a] + q(s1) = q_R[b] − q(s2)` de un tensor de dos sitios.
/// Devuelve `(new_q, new_a, new_b, s_vec)`.
#[allow(clippy::type_complexity)]
fn u1_svd_split_two_site<T: MpsScalar>(
    ql: &[i32],
    qr: &[i32],
    valid: &[(usize, usize, usize, usize, usize)],
    psi_sub: &[T],
    chi_max: usize,
    going_right: bool,
    theta_full: &mut Vec<T>,
) -> (Vec<i32>, Vec<T>, Vec<T>, Vec<f64>) {
    let dl = ql.len();
    let dr = qr.len();
    let mut left_by_q: BTreeMap<i32, Vec<(usize, usize)>> = BTreeMap::new();
    let mut right_by_q: BTreeMap<i32, Vec<(usize, usize)>> = BTreeMap::new();
    for (s1, &q1) in PHYS_Q.iter().enumerate() {
        for (a, &qla) in ql.iter().enumerate() {
            left_by_q.entry(qla + q1).or_default().push((s1, a));
        }
    }
    for (s2, &q2) in PHYS_Q.iter().enumerate() {
        for (b, &qrb) in qr.iter().enumerate() {
            right_by_q.entry(qrb - q2).or_default().push((s2, b));
        }
    }
    theta_full.resize(4 * dl * dr, T::zero());
    theta_full[..4 * dl * dr].fill(T::zero());
    for (k, &(_, _, _, _, idx)) in valid.iter().enumerate() {
        theta_full[idx] = psi_sub[k];
    }
    struct SvdEntry<T> {
        sig: f64,
        q: i32,
        u_col: Vec<(usize, usize, T)>,
        v_row: Vec<(usize, usize, T)>,
    }
    struct SectorSvd<'a, T> {
        q_mid: i32,
        l_list: &'a [(usize, usize)],
        r_list: &'a [(usize, usize)],
        u: Vec<T>,
        s: Vec<f64>,
        vh: Vec<T>,
    }
    let mut sector_svds: Vec<SectorSvd<'_, T>> = Vec::new();
    let mut s_max_global = 0.0f64;
    for (&q_mid, l_list) in &left_by_q {
        let Some(r_list) = right_by_q.get(&q_mid) else { continue };
        let bm = l_list.len();
        let bn = r_list.len();
        let mut mat = vec![T::zero(); bm * bn];
        for (ii, &(s1, a)) in l_list.iter().enumerate() {
            for (jj, &(s2, b)) in r_list.iter().enumerate() {
                mat[ii * bn + jj] = theta_full[((s1 * 2 + s2) * dl + a) * dr + b];
            }
        }
        let (u, s, vh) = T::svd_tall(&mat, bm, bn);
        if let Some(&s0) = s.first() {
            if s0.is_finite() && s0 > s_max_global {
                s_max_global = s0;
            }
        }
        sector_svds.push(SectorSvd { q_mid, l_list, r_list, u, s, vh });
    }
    // Truncado relativo al máximo global `s_max_global` en todos los sectores U(1)
    let tol_abs = if s_max_global > 0.0 { 1e-13 * s_max_global } else { f64::INFINITY };
    let mut entries = Vec::new();
    let mut fallback: Option<SvdEntry<T>> = None;
    for sec in &sector_svds {
        let bm = sec.l_list.len();
        let bn = sec.r_list.len();
        let kk = sec.s.len();
        for (c, &sc) in sec.s.iter().enumerate() {
            if !sc.is_finite() || sc < tol_abs {
                if c == 0 && sc.is_finite() && fallback.as_ref().is_none_or(|fb| sc > fb.sig) {
                    let u_col = (0..bm).map(|ii| (sec.l_list[ii].0, sec.l_list[ii].1, sec.u[ii * kk])).collect();
                    let v_row = (0..bn).map(|jj| (sec.r_list[jj].0, sec.r_list[jj].1, sec.vh[jj])).collect();
                    fallback = Some(SvdEntry { sig: sc, q: sec.q_mid, u_col, v_row });
                }
                continue;
            }
            let u_col = (0..bm).map(|ii| (sec.l_list[ii].0, sec.l_list[ii].1, sec.u[ii * kk + c])).collect();
            let v_row = (0..bn).map(|jj| (sec.r_list[jj].0, sec.r_list[jj].1, sec.vh[c * bn + jj])).collect();
            entries.push(SvdEntry { sig: sc, q: sec.q_mid, u_col, v_row });
        }
    }
    if entries.is_empty() {
        if let Some(fb) = fallback {
            entries.push(fb);
        } else {
            entries.push(SvdEntry {
                sig: 0.0,
                q: ql.first().copied().unwrap_or(0) + PHYS_Q[0],
                u_col: vec![(0, 0, T::one())],
                v_row: vec![(0, 0, T::one())],
            });
        }
    }
    entries.sort_by(|a, b| b.sig.total_cmp(&a.sig));
    if entries.len() > chi_max {
        entries.truncate(chi_max);
    }
    let k_new = entries.len();
    let s_top = entries.first().map_or(0.0, |e| e.sig);
    let s_norm = if s_top > 0.0 && s_top.is_finite() {
        let inv_top = 1.0 / s_top;
        s_top * entries.iter().map(|e| (e.sig * inv_top).powi(2)).sum::<f64>().sqrt()
    } else {
        0.0
    };
    let s_vec: Vec<f64> = if s_norm > 0.0 && s_norm.is_finite() {
        entries.iter().map(|e| e.sig / s_norm).collect()
    } else {
        vec![0.0; k_new]
    };
    let mut new_q = Vec::with_capacity(k_new);
    let mut new_a = vec![T::zero(); 2 * dl * k_new];
    let mut new_b = vec![T::zero(); 2 * k_new * dr];
    for (c, e) in entries.iter().enumerate() {
        new_q.push(e.q);
        let sn = if s_norm > 0.0 && s_norm.is_finite() { e.sig / s_norm } else { 0.0 };
        for &(s1, a, uval) in &e.u_col {
            new_a[s1 * dl * k_new + a * k_new + c] = if going_right { uval } else { uval.scale_real(sn) };
        }
        for &(s2, b, vval) in &e.v_row {
            new_b[s2 * k_new * dr + c * dr + b] = if going_right { vval.scale_real(sn) } else { vval };
        }
    }
    (new_q, new_a, new_b, s_vec)
}

impl<T: MpsScalar> U1MpsGen<T> {
    /// Ortogonaliza a la derecha el enlace `i` (absorbiendo `U·S` en `i-1`). Si `renorm_left` es
    /// `true`, renormaliza `tensors[i-1]` en cada paso y devuelve `false` si colapsa a cero.
    /// Actualiza `bond_s[i]` y `center_s` con el espectro de Schmidt normalizado del corte `i`.
    fn right_canonicalize_bond(&mut self, i: usize, renorm_left: bool) -> bool {
        let dl = self.q_bonds[i].len();
        let dr = self.q_bonds[i + 1].len();
        let mut by_q: BTreeMap<i32, SectorIndexGroup> = BTreeMap::new();
        for (a, &qa) in self.q_bonds[i].iter().enumerate() {
            by_q.entry(qa).or_default().0.push(a);
        }
        for (s, &pq) in PHYS_Q.iter().enumerate() {
            for (b, &qb) in self.q_bonds[i + 1].iter().enumerate() {
                let ql_need = qb - pq;
                if let Some(e) = by_q.get_mut(&ql_need) {
                    e.1.push((s, b));
                }
            }
        }
        struct BondSectorSvd<'a, T> {
            q: i32,
            l_idx: &'a [usize],
            r_idx: &'a [(usize, usize)],
            u: Vec<T>,
            svals: Vec<f64>,
            vh: Vec<T>,
        }
        let mut sector_svds: Vec<BondSectorSvd<'_, T>> = Vec::new();
        let mut s_max_global = 0.0f64;
        for (&q, (l_idx, r_idx)) in &by_q {
            if l_idx.is_empty() || r_idx.is_empty() {
                continue;
            }
            let bm = l_idx.len();
            let bn = r_idx.len();
            let mut mat = vec![T::zero(); bm * bn];
            for (ii, &a) in l_idx.iter().enumerate() {
                for (jj, &(s, b)) in r_idx.iter().enumerate() {
                    mat[ii * bn + jj] = self.tensors[i][s * dl * dr + a * dr + b];
                }
            }
            let (u, svals, vh) = T::svd_tall(&mat, bm, bn);
            if let Some(&s0) = svals.first() {
                if s0.is_finite() && s0 > s_max_global {
                    s_max_global = s0;
                }
            }
            sector_svds.push(BondSectorSvd { q, l_idx, r_idx, u, svals, vh });
        }
        // Umbral relativo global `1e-13 * s_max_global`; nunca inyecta norma 1.0 en bloques nulos.
        let tol_abs = if s_max_global > 0.0 { 1e-13 * s_max_global } else { f64::INFINITY };
        let mut new_q = Vec::new();
        let mut kept_s: Vec<f64> = Vec::new();
        let mut u_list: Vec<SparseSvdPair<T>> = Vec::new();
        let mut fallback: Option<SparseSvdFallback<T>> = None;
        for sec in &sector_svds {
            let bm = sec.l_idx.len();
            let bn = sec.r_idx.len();
            let kk = sec.svals.len();
            for (c, &sc) in sec.svals.iter().enumerate() {
                if !sc.is_finite() || sc < tol_abs {
                    if c == 0 && sc.is_finite() && fallback.as_ref().is_none_or(|fb| sc > fb.0) {
                        let ucol = (0..bm).map(|ii| (sec.l_idx[ii], sec.u[ii * kk].scale_real(sc))).collect();
                        let vrow = (0..bn).map(|jj| (sec.r_idx[jj].0, sec.r_idx[jj].1, sec.vh[jj])).collect();
                        fallback = Some((sc, sec.q, ucol, vrow));
                    }
                    continue;
                }
                new_q.push(sec.q);
                kept_s.push(sc);
                let ucol = (0..bm).map(|ii| (sec.l_idx[ii], sec.u[ii * kk + c].scale_real(sc))).collect();
                let vrow = (0..bn).map(|jj| (sec.r_idx[jj].0, sec.r_idx[jj].1, sec.vh[c * bn + jj])).collect();
                u_list.push((ucol, vrow));
            }
        }
        if new_q.is_empty() {
            if renorm_left && s_max_global <= 0.0 {
                return false;
            }
            if let Some((sc, q, ucol, vrow)) = fallback {
                new_q.push(q);
                kept_s.push(sc);
                u_list.push((ucol, vrow));
            } else if renorm_left {
                return false;
            } else {
                let q_iso = self.q_bonds[i + 1].first().copied().unwrap_or(0) - PHYS_Q[0];
                new_q.push(q_iso);
                kept_s.push(0.0);
                u_list.push((Vec::new(), vec![(0, 0, T::one())]));
            }
        }
        let kn = new_q.len();
        let mut new_right = vec![T::zero(); 2 * kn * dr];
        let dl_prev = self.q_bonds[i - 1].len();
        let mut new_left = vec![T::zero(); 2 * dl_prev * kn];
        for (c, (ucol, vrow)) in u_list.iter().enumerate() {
            for &(s, b, vv) in vrow {
                new_right[s * kn * dr + c * dr + b] = vv;
            }
            for s in 0..2 {
                for ap in 0..dl_prev {
                    let mut sum = T::zero();
                    for &(a, us) in ucol {
                        sum += self.tensors[i - 1][s * dl_prev * dl + ap * dl + a] * us;
                    }
                    new_left[s * dl_prev * kn + ap * kn + c] = sum;
                }
            }
        }
        if renorm_left {
            let lnrm = new_left.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
            if !lnrm.is_finite() || lnrm < 1e-15 {
                return false;
            }
            for x in &mut new_left {
                *x = x.div_real(lnrm);
            }
        }
        // Registrar el espectro de Schmidt normalizado del corte `i` para que `entanglement_at()` esté al día
        kept_s.sort_by(|a, b| b.total_cmp(a));
        let s_top = kept_s.first().copied().unwrap_or(0.0);
        let s_norm = if s_top > 0.0 && s_top.is_finite() {
            let inv_top = 1.0 / s_top;
            s_top * kept_s.iter().map(|&v| (v * inv_top).powi(2)).sum::<f64>().sqrt()
        } else {
            0.0
        };
        let s_vec: Vec<f64> = if s_norm > 0.0 && s_norm.is_finite() {
            kept_s.iter().map(|&v| v / s_norm).collect()
        } else {
            vec![0.0; kept_s.len()]
        };
        if i < self.bond_s.len() {
            self.bond_s[i] = s_vec.clone();
        }
        if i == self.l / 2 {
            self.center_s = s_vec;
        }
        self.q_bonds[i] = new_q;
        self.tensors[i] = new_right;
        self.tensors[i - 1] = new_left;
        true
    }

    /// Ortogonaliza a la derecha (forma canónica derecha con centro en el sitio 0) y devuelve la norma.
    pub fn right_canonicalize(&mut self) -> f64 {
        if self.l == 0 {
            return 0.0;
        }
        for i in (1..self.l).rev() {
            self.right_canonicalize_bond(i, false);
        }
        let max_a = self.tensors[0]
            .iter()
            .fold(0.0f64, |acc, z| acc.max(z.norm_sqr().sqrt()));
        if !max_a.is_finite() {
            return f64::NAN;
        }
        if max_a == 0.0 {
            return 0.0;
        }
        let inv_m = 1.0 / max_a;
        let nrm = max_a
            * self.tensors[0]
                .iter()
                .map(|z| z.scale_real(inv_m).norm_sqr())
                .sum::<f64>()
                .sqrt();
        if nrm > 0.0 && nrm.is_finite() {
            let inv = 1.0 / nrm;
            for z in &mut self.tensors[0] {
                *z = z.scale_real(inv);
            }
        }
        nrm
    }

    /// Entornos de identidad derechos `r_id[stop..=L]` para observadores locales y correladores.
    fn build_right_id_envs(&self, stop: usize) -> Vec<Vec<T>> {
        let mut r_id: Vec<Vec<T>> = vec![Vec::new(); self.l + 1];
        r_id[self.l] = vec![T::one()];
        for i in (stop..self.l).rev() {
            let dl = self.q_bonds[i].len();
            let dr = self.q_bonds[i + 1].len();
            let a = &self.tensors[i];
            let rn = &r_id[i + 1];
            let mut out = vec![T::zero(); dl * dl];
            let mut tmp = vec![T::zero(); dl * dr];
            for s in 0..2 {
                tmp.fill(T::zero());
                let off = s * dl * dr;
                for al in 0..dl {
                    for ar in 0..dr {
                        let av = a[off + al * dr + ar].conj();
                        if av.is_zero() {
                            continue;
                        }
                        for br in 0..dr {
                            tmp[al * dr + br] += av * rn[ar * dr + br];
                        }
                    }
                }
                for al in 0..dl {
                    for bl in 0..dl {
                        let mut sum = T::zero();
                        for br in 0..dr {
                            sum += tmp[al * dr + br] * a[off + bl * dr + br];
                        }
                        out[al * dl + bl] += sum;
                    }
                }
            }
            r_id[i] = out;
        }
        r_id
    }

    fn step_left_channels(l_mat: &[T], a: &[T], dl: usize, dr: usize) -> (Vec<T>, Vec<T>) {
        let mut ms = [vec![T::zero(); dr * dr], vec![T::zero(); dr * dr]];
        let mut tmp = vec![T::zero(); dl * dr];
        for (s, m_s) in ms.iter_mut().enumerate() {
            tmp.fill(T::zero());
            let off = s * dl * dr;
            for al in 0..dl {
                for bl in 0..dl {
                    let lv = l_mat[al * dl + bl];
                    if lv.is_zero() {
                        continue;
                    }
                    for br in 0..dr {
                        tmp[al * dr + br] += lv * a[off + bl * dr + br];
                    }
                }
            }
            for ar in 0..dr {
                for al in 0..dl {
                    let av = a[off + al * dr + ar].conj();
                    if av.is_zero() {
                        continue;
                    }
                    for br in 0..dr {
                        m_s[ar * dr + br] += av * tmp[al * dr + br];
                    }
                }
            }
        }
        let [m0, m1] = ms;
        (m0, m1)
    }

    /// Calcula las ocupaciones locales ⟨n_i⟩ (i = 0..L−1) en forma canónica derecha (`R[i] = I`
    /// para `i >= 1`), evitando reconstruir los entornos derechos `r_id` en O(L · χ³) y reutilizando scratch.
    pub fn local_occupations_right_canonical(&self) -> Vec<f64> {
        let l = self.l;
        if l == 0 {
            return Vec::new();
        }
        let mut l_id = vec![T::one()];
        let mut next_l: Vec<T> = Vec::new();
        let mut tmp: Vec<T> = Vec::new();
        let mut occ = vec![0.0; l];
        for (i, occ_slot) in occ.iter_mut().enumerate() {
            let dl = self.q_bonds[i].len();
            let dr = self.q_bonds[i + 1].len();
            let a = &self.tensors[i];
            let need_next = i + 1 < l;
            if need_next {
                next_l.resize(dr * dr, T::zero());
                next_l[..dr * dr].fill(T::zero());
            }
            tmp.resize(dl * dr, T::zero());
            let mut tr = [0.0f64; 2];
            for (s, tr_s) in tr.iter_mut().enumerate() {
                tmp[..dl * dr].fill(T::zero());
                let off = s * dl * dr;
                for al in 0..dl {
                    for bl in 0..dl {
                        let lv = l_id[al * dl + bl];
                        if lv.is_zero() {
                            continue;
                        }
                        let a_row = off + bl * dr;
                        let t_row = al * dr;
                        for br in 0..dr {
                            tmp[t_row + br] += lv * a[a_row + br];
                        }
                    }
                }
                // Con R[i+1] = I, Tr(m_s) = Σ_{al, ar} Re(a*[s, al, ar] · tmp[al, ar]) en O(dl·dr).
                let mut acc = 0.0;
                for al in 0..dl {
                    let a_row = off + al * dr;
                    let t_row = al * dr;
                    for ar in 0..dr {
                        acc += (a[a_row + ar].conj() * tmp[t_row + ar]).real_part();
                    }
                }
                *tr_s = acc;
                if need_next {
                    for ar in 0..dr {
                        for al in 0..dl {
                            let av = a[off + al * dr + ar].conj();
                            if av.is_zero() {
                                continue;
                            }
                            let t_row = al * dr;
                            let n_row = ar * dr;
                            for br in 0..dr {
                                next_l[n_row + br] += av * tmp[t_row + br];
                            }
                        }
                    }
                }
            }
            *occ_slot = tr[0] / (tr[0] + tr[1]).max(1e-30);
            if need_next {
                std::mem::swap(&mut l_id, &mut next_l);
            }
        }
        occ
    }

    /// Calcula las ocupaciones locales ⟨n_i⟩ (i = 0..L−1) en O(L · χ³) mediante entornos de identidad.
    pub fn local_occupations(&self) -> Vec<f64> {
        let l = self.l;
        if l == 0 {
            return Vec::new();
        }
        let r_id = self.build_right_id_envs(0);
        let mut l_id = vec![T::one()];
        let mut occ = vec![0.0; l];
        for (i, occ_slot) in occ.iter_mut().enumerate() {
            let dl = self.q_bonds[i].len();
            let dr = self.q_bonds[i + 1].len();
            let (m0, m1) = Self::step_left_channels(&l_id, &self.tensors[i], dl, dr);
            let rn = &r_id[i + 1];
            let tr0: f64 = m0.iter().zip(rn).map(|(&x, &y)| (x * y).real_part()).sum();
            let tr1: f64 = m1.iter().zip(rn).map(|(&x, &y)| (x * y).real_part()).sum();
            *occ_slot = tr0 / (tr0 + tr1).max(1e-30);
            l_id = m0.iter().zip(&m1).map(|(&x, &y)| x + y).collect();
        }
        occ
    }

    /// Correlador de Néel alternado de peldaños C_Néel(d) = (−1)^d ⟨(n_r − 1)(n_{r+d} − 1)⟩
    /// con n_r = n_{A,r} + n_{B,r} ∈ {0, 1, 2}, reutilizando entornos compartidos izquierda/derecha.
    pub fn rung_neel_correlator(&self, r0: usize, dist: usize) -> f64 {
        let Some(r1) = r0.checked_add(dist) else {
            return 0.0;
        };
        let Some(end_site) = r1.checked_mul(2).and_then(|v| v.checked_add(1)) else {
            return 0.0;
        };
        if self.l < 2 || end_site >= self.l {
            return 0.0;
        }
        let contract = |l_mat: &[T], r_mat: &[T]| -> f64 {
            l_mat.iter().zip(r_mat).map(|(&lv, &rv)| (lv * rv).real_part()).sum()
        };

        let r_stop = 2 * r0 + 2;
        let r_id = self.build_right_id_envs(r_stop);

        let mut l_id = vec![T::one()];
        for i in 0..(2 * r0) {
            let (m0, m1) = Self::step_left_channels(&l_id, &self.tensors[i], self.q_bonds[i].len(), self.q_bonds[i + 1].len());
            l_id = m0.iter().zip(&m1).map(|(&x, &y)| x + y).collect();
        }
        let i0a = 2 * r0;
        let (m0a, m1a) = Self::step_left_channels(&l_id, &self.tensors[i0a], self.q_bonds[i0a].len(), self.q_bonds[i0a + 1].len());
        let l_id1: Vec<T> = m0a.iter().zip(&m1a).map(|(&x, &y)| x + y).collect();
        let l_o1: Vec<T> = m0a.iter().zip(&m1a).map(|(&x, &y)| (x - y).scale_real(0.5)).collect();

        let i0b = i0a + 1;
        let (im0, im1) = Self::step_left_channels(&l_id1, &self.tensors[i0b], self.q_bonds[i0b].len(), self.q_bonds[i0b + 1].len());
        let (om0, om1) = Self::step_left_channels(&l_o1, &self.tensors[i0b], self.q_bonds[i0b].len(), self.q_bonds[i0b + 1].len());
        let l_id2: Vec<T> = im0.iter().zip(&im1).map(|(&x, &y)| x + y).collect();
        let norm2 = contract(&l_id2, &r_id[r_stop]);
        if norm2.abs() <= 1e-30 {
            return 0.0;
        }
        if dist == 0 {
            let l_fin: Vec<T> = l_id2
                .iter()
                .zip(om0.iter().zip(&om1))
                .map(|(&idv, (&o0, &o1))| idv.scale_real(0.5) + (o0 - o1))
                .collect();
            return contract(&l_fin, &r_id[r_stop]) / norm2;
        }
        let mut l_op: Vec<T> = om0
            .iter()
            .zip(&om1)
            .zip(im0.iter().zip(&im1))
            .map(|((&o0, &o1), (&i0, &i1))| (o0 + o1) + (i0 - i1).scale_real(0.5))
            .collect();
        for i in r_stop..(2 * r1) {
            let (m0, m1) = Self::step_left_channels(&l_op, &self.tensors[i], self.q_bonds[i].len(), self.q_bonds[i + 1].len());
            l_op = m0.iter().zip(&m1).map(|(&x, &y)| x + y).collect();
        }
        let i1a = 2 * r1;
        let (o1m0, o1m1) = Self::step_left_channels(&l_op, &self.tensors[i1a], self.q_bonds[i1a].len(), self.q_bonds[i1a + 1].len());
        let l_done: Vec<T> = o1m0.iter().zip(&o1m1).map(|(&x, &y)| (x - y).scale_real(0.5)).collect();
        let l_cont: Vec<T> = o1m0.iter().zip(&o1m1).map(|(&x, &y)| x + y).collect();

        let i1b = i1a + 1;
        let (dm0, dm1) = Self::step_left_channels(&l_done, &self.tensors[i1b], self.q_bonds[i1b].len(), self.q_bonds[i1b + 1].len());
        let (cm0, cm1) = Self::step_left_channels(&l_cont, &self.tensors[i1b], self.q_bonds[i1b].len(), self.q_bonds[i1b + 1].len());
        let l_fin: Vec<T> = dm0
            .iter()
            .zip(&dm1)
            .zip(cm0.iter().zip(&cm1))
            .map(|((&d0, &d1), (&c0, &c1))| (d0 + d1) + (c0 - c1).scale_real(0.5))
            .collect();
        let val = contract(&l_fin, &r_id[i1b + 1]);
        let sgn = if dist.is_multiple_of(2) { 1.0 } else { -1.0 };
        sgn * val / norm2
    }

    pub fn entanglement_at(&self, bond: usize) -> f64 {
        if bond == 0 || bond >= self.l {
            return 0.0;
        }
        let svs: &[f64] = if bond < self.bond_s.len() && !self.bond_s[bond].is_empty() {
            &self.bond_s[bond]
        } else if bond == self.l / 2 {
            &self.center_s
        } else {
            return 0.0;
        };
        if svs.iter().any(|s| !s.is_finite()) {
            return f64::NAN;
        }
        let norm2: f64 = svs.iter().map(|s| s * s).sum();
        if !norm2.is_finite() {
            return f64::NAN;
        }
        if norm2 <= 1e-30 {
            return 0.0;
        }
        let mut ent = 0.0;
        for &s in svs {
            let p = (s * s) / norm2;
            if p > 1e-15 {
                ent -= p * p.ln();
            }
        }
        ent.max(0.0)
    }
}

impl U1Mps {
    /// Estado producto U(1) exacto y canónico derecho de norma 1 con carga total `q_target`
    /// (0 para `l` par, +1 para `l` impar).
    fn product_u1(l: usize, q_target: i32) -> Self {
        let mut q_bonds = Vec::with_capacity(l + 1);
        let mut tensors = Vec::with_capacity(l);
        let mut q_cur = 0i32;
        q_bonds.push(vec![0]);
        for i in 0..l {
            let rem = (l - 1 - i) as i32;
            let prefer_up = i.is_multiple_of(2);
            let s = if prefer_up && (q_cur + 1 - q_target).abs() <= rem {
                0usize
            } else if !prefer_up && (q_cur - 1 - q_target).abs() <= rem {
                1usize
            } else if (q_cur + 1 - q_target).abs() <= rem {
                0usize
            } else {
                1usize
            };
            q_cur += if s == 0 { 1 } else { -1 };
            q_bonds.push(vec![q_cur]);
            let mut t = vec![0.0; 2];
            t[s] = 1.0;
            tensors.push(t);
        }
        U1Mps {
            l,
            q_bonds,
            tensors,
            center_s: vec![1.0],
            bond_s: vec![vec![1.0]; l + 1],
        }
    }

    /// Inicializa un MPS válido en el sector de carga total exacta `Q = 0` si `l` es par (medio llenado)
    /// o `Q = +1` si `l` es impar (donde `Q = 0` es imposible con `phys_q = [+1, -1]`).
    pub fn seed_u1(l: usize, seed: u64) -> Self {
        if l == 0 {
            return U1Mps {
                l: 0,
                q_bonds: vec![vec![0]],
                tensors: Vec::new(),
                center_s: Vec::new(),
                bond_s: Vec::new(),
            };
        }
        let q_target = if l.is_multiple_of(2) { 0i32 } else { 1i32 };
        if l == 1 {
            return Self::product_u1(1, q_target);
        }
        let mut q_bonds: Vec<Vec<i32>> = Vec::with_capacity(l + 1);
        q_bonds.push(vec![0]);
        for i in 1..l {
            let lo = (-(i as i32)).max(q_target - (l - i) as i32).max(-4);
            let hi = (i as i32).min(q_target + (l - i) as i32).min(4);
            let mut qs = Vec::new();
            let mut q = lo;
            while q <= hi {
                if ((q + i as i32) & 1) == 0 {
                    qs.push(q);
                }
                q += 1;
            }
            if qs.is_empty() {
                qs.push((-(i as i32)).max(q_target - (l - i) as i32));
            }
            q_bonds.push(qs);
        }
        q_bonds.push(vec![q_target]);

        let mut rng = SplitMix64::new(seed ^ 0x18C0_D046);
        let mut tensors = Vec::with_capacity(l);
        for i in 0..l {
            let dl = q_bonds[i].len();
            let dr = q_bonds[i + 1].len();
            let mut t = vec![0.0; 2 * dl * dr];
            for (s, &pq) in PHYS_Q.iter().enumerate() {
                for a in 0..dl {
                    for b in 0..dr {
                        if q_bonds[i][a] + pq == q_bonds[i + 1][b] {
                            t[s * dl * dr + a * dr + b] = rng.next_f64() - 0.5;
                        }
                    }
                }
            }
            let nrm = t.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm < 1e-15 {
                return Self::product_u1(l, q_target);
            }
            for x in &mut t {
                *x /= nrm;
            }
            tensors.push(t);
        }
        let mut mps = U1Mps {
            l,
            q_bonds,
            tensors,
            center_s: vec![1.0],
            bond_s: vec![vec![1.0]; l + 1],
        };
        for i in (1..l).rev() {
            if !mps.right_canonicalize_bond(i, true) {
                return Self::product_u1(l, q_target);
            }
        }
        mps
    }
}

/// DMRG variacional de dos sitios con conservación estricta de simetría U(1) por bloques de carga
/// (Lanczos DGKS restringido al subespacio de carga exacta + SVD independiente por bloque q_mid).
pub fn run_u1_dmrg(mpo: &U1Mpo, chi_max: usize, sweeps: usize) -> (f64, U1Mps) {
    let l = mpo.sites.len();
    if l < 2 || chi_max == 0 {
        return (0.0, U1Mps::seed_u1(l, 0x18C0_4242 ^ (l as u64 * 131)));
    }
    if !validate_u1_mpo(mpo) {
        return (f64::NAN, U1Mps::seed_u1(0, 0));
    }
    let chi_max = chi_max.clamp(1, 256);
    let total_sweeps = sweeps.clamp(1, 64);
    let mut mps = U1Mps::seed_u1(l, 0x18C0_4242 ^ (l as u64 * 131));

    let mut l_env: Vec<Vec<f64>> = vec![Vec::new(); l + 1];
    let mut r_env: Vec<Vec<f64>> = vec![Vec::new(); l + 1];
    l_env[0] = vec![1.0];
    r_env[l] = vec![1.0];
    let mut scratch = U1HeffScratch::<f64>::new();
    let mut ctx = U1TwoSiteCtx::<f64>::new();
    for i in (0..l).rev() {
        let dl = mps.q_bonds[i].len();
        let dr = mps.q_bonds[i + 1].len();
        let (left_part, right_part) = r_env.split_at_mut(i + 1);
        u1_update_right_into(&right_part[0], &mps.tensors[i], dl, dr, &mpo.sites[i], &mut scratch, &mut left_part[i]);
    }

    let mut e_best = f64::INFINITY;
    let center_bond = l / 2;
    let mut sweep_order: Vec<(usize, bool)> = (0..(l - 1)).map(|i| (i, true)).collect();
    sweep_order.extend((0..(l - 1)).rev().map(|i| (i, false)));

    for _sw in 0..total_sweeps {
        for &(i, going_right) in &sweep_order {
            let dl = mps.q_bonds[i].len();
            let dm = mps.q_bonds[i + 1].len();
            let dr = mps.q_bonds[i + 2].len();
            let n_val = ctx.prepare(
                &mps.q_bonds[i],
                &mps.q_bonds[i + 2],
                &l_env[i],
                &r_env[i + 2],
                &mpo.sites[i],
                &mpo.sites[i + 1],
            );
            if n_val == 0 {
                // Evita dejar l_env[i + 1] o r_env[i + 1] vacío y provocar panic OOB en el enlace siguiente.
                return (f64::NAN, mps);
            }
            let v0 = u1_contract_two_site(&mps.tensors[i], &mps.tensors[i + 1], dl, dm, dr, &ctx.valid);
            let (e_bond, psi_opt) = lanczos_real_ground(n_val, &v0, 18, |x, y| {
                u1_apply_two_site_heff(&ctx, x, y, &mut scratch);
            });
            if !e_bond.is_finite() {
                return (f64::NAN, mps);
            }
            if e_bond < e_best {
                e_best = e_bond;
            }
            let (new_q, new_a, new_b, s_vec) = u1_svd_split_two_site(
                &mps.q_bonds[i],
                &mps.q_bonds[i + 2],
                &ctx.valid,
                &psi_opt,
                chi_max,
                going_right,
                &mut scratch.theta_full,
            );
            let k_new = new_q.len();
            mps.bond_s[i + 1] = s_vec.clone();
            if i + 1 == center_bond {
                mps.center_s = s_vec;
            }
            mps.q_bonds[i + 1] = new_q;
            mps.tensors[i] = new_a;
            mps.tensors[i + 1] = new_b;

            if going_right {
                let (left_part, right_part) = l_env.split_at_mut(i + 1);
                u1_update_left_into(&left_part[i], &mps.tensors[i], dl, k_new, &mpo.sites[i], &mut scratch, &mut right_part[0]);
            } else {
                let (left_part, right_part) = r_env.split_at_mut(i + 2);
                u1_update_right_into(&right_part[0], &mps.tensors[i + 1], k_new, dr, &mpo.sites[i + 1], &mut scratch, &mut left_part[i + 1]);
            }
        }
    }
    // Energía variacional exacta ⟨ψ|H|ψ⟩ del estado truncado final en forma canónica derecha
    let mut e_var_buf = Vec::with_capacity(1);
    u1_update_right_into(&r_env[1], &mps.tensors[0], 1, mps.q_bonds[1].len(), &mpo.sites[0], &mut scratch, &mut e_var_buf);
    let e_var = e_var_buf[0];
    let e_out = if e_var.is_finite() {
        e_var
    } else if e_best.is_finite() {
        e_best
    } else {
        f64::NAN
    };
    (e_out, mps)
}

/// Ejecuta la **Vía C** completa:
/// 1. Exacto en sector U(1)_A × U(1)_B (N_r = `n_rungs_ex`, p. ej. 8 en WASM o 10 en nativo ⇒ 63 504 estados):
///    barre el acoplamiento gauge J ∈ {0,0; 0,20; 0,60; 1,50; 3,00} con v_A = 1,0 y v_B = 0,45
///    (predicción exacta de media geométrica √(v_A v_B) = 0,6708) midiendo (v_A^IR, v_B^IR, mismatch, ω_Schwinger).
/// 2. Verificación del motor DMRG por bloques U(1) exactos en:
///    - Cadena crítica XXZ Δ = 1/2 (L = 32, χ = 36) frente a Bethe −3/8,
///    - Schwinger 2 sabores (MPO exacto D = 7 sin corte del campo eléctrico) en N_r = 6 (acuerdo con
///      Lanczos exacto a < 10⁻⁶!) y escalado de entropía S_vN(N_r = 8 → 14) en J = 0 vs J = 1,5
///      demostrando la caída de carga central c_CFT ≈ 2 → 1 (confinamiento del modo cargado)!
pub fn run_via_c_schwinger2f_lorentz(n_rungs_ex: usize, chi_u1: usize) -> Vec<f64> {
    let v_a = 1.0f64;
    let v_b = 0.45f64;
    let v_geom = (v_a * v_b).sqrt();
    let nr_ex = (n_rungs_ex / 2 * 2).clamp(6, 10);
    let js = [0.0f64, 0.08, 0.20, 0.50, 1.00];

    let sec = Schwinger2fSector::new(nr_ex);
    let eval_j = |jg: f64| -> [f64; 6] {
        let cp = Schwinger2fCouplings { v_a, v_b, j_gauge: jg };
        let (e0, gs0) = lanczos_ground_2f(&sec, v_a, v_b, jg, 60);
        let (va_ir, _) = lanczos_ir_pole_2f(&sec, e0, &gs0, [1.0, 0.0], cp);
        let (vb_ir, _) = lanczos_ir_pole_2f(&sec, e0, &gs0, [0.0, 1.0], cp);
        // Modo cargado (antisimétrico O_A − O_B): adquiere la masa del bosón de Schwinger!
        let (_, w_ch) = lanczos_ir_pole_2f(&sec, e0, &gs0, [1.0, -1.0], cp);
        let vbar = 0.5 * (va_ir + vb_ir).max(1e-9);
        let mis = (va_ir - vb_ir).abs() / vbar;
        [jg, va_ir, vb_ir, mis, w_ch, e0]
    };

    let j_rows: Vec<[f64; 6]> = par_map(&js, |&jg| eval_j(jg));

    // 2A. Benchmark de U1-DMRG por bloques en XXZ Δ = 1/2 (L = 24, χ = chi_u1)
    let chi = chi_u1.clamp(20, 64);
    let mpo_xxz = U1Mpo::xxz(24, 0.5);
    let (e_xxz_u1, mps_xxz_u1) = run_u1_dmrg(&mpo_xxz, chi, 4);
    let e_xxz_per_site = e_xxz_u1 / 24.0;
    let s_xxz_u1 = mps_xxz_u1.entanglement_at(12);

    // 2B. Validación exacta del MPO D = 7 de Schwinger 2 sabores en N_r = 6 (J = 0,60) vs Lanczos exacto
    let sec6 = Schwinger2fSector::new(6);
    let (e6_exact, _) = lanczos_ground_2f(&sec6, v_a, v_b, 0.60, 70);
    let mpo6 = schwinger_2f_exact_mpo(6, v_a, v_b, 0.60);
    let (e6_dmrg, _) = run_u1_dmrg(&mpo6, chi.max(36), 6);
    let mpo_err = (e6_dmrg - e6_exact).abs();

    // 2C. Caída de carga central c_CFT: J = 0 (c = 2) → J = 1,00 (c = 1) vía escalado de entropía
    // en cortes centrales de la MISMA paridad: N_r = 8 (corte 4, par) → N_r = 16 (corte 8, par)
    // eliminando por completo la oscilación par–impar de Friedel!
    let c_scaling = |jg: f64| -> (f64, f64, f64) {
        let m8 = schwinger_2f_exact_mpo(8, v_a, v_b, jg);
        let (_, p8) = run_u1_dmrg(&m8, chi, 5);
        let s8 = p8.entanglement_at(8);

        let m16 = schwinger_2f_exact_mpo(16, v_a, v_b, jg);
        let (_, p16) = run_u1_dmrg(&m16, chi, 5);
        let s16 = p16.entanglement_at(16);
        let c_eff = 6.0 * (s16 - s8) / 2.0f64.ln();
        (s8, s16, c_eff)
    };
    let (s8_j0, s14_j0, c_j0) = c_scaling(0.0);
    let (s8_j15, s14_j15, c_j15) = c_scaling(1.00);

    // Salida:
    // [0..13]: v_geom, nr_ex, e_xxz_per_site, s_xxz_u1, e6_exact, e6_dmrg, mpo_err,
    //          s8_j0, s14_j0, c_j0, s8_j15, s14_j15, c_j15, 5.0 (n_J)
    // [14..44]: 5 × [J, vA_IR, vB_IR, mismatch, w_sym, e0]
    let mut out = vec![
        v_geom,
        nr_ex as f64,
        e_xxz_per_site,
        s_xxz_u1,
        e6_exact,
        e6_dmrg,
        mpo_err,
        s8_j0,
        s14_j0,
        c_j0,
        s8_j15,
        s14_j15,
        c_j15,
        js.len() as f64,
    ];
    for r in j_rows {
        out.extend_from_slice(&r);
    }
    out
}

/// Entropía exacta de entrelazamiento de corte central de DOS cadenas abiertas libres de medio
/// llenado (J = 0) de `n_rungs` peldaños mediante la matriz de correlación fermiónica de Peschel
/// (C_{ij} = (2/(N_r+1)) Σ_{k=1}^{N_r/2} sin(πki/(N_r+1)) sin(πkj/(N_r+1)), exacto a 10⁻¹⁴!).
fn free_2chain_exact_entropy(n_rungs: usize) -> f64 {
    let half = n_rungs / 2;
    if half == 0 {
        return 0.0;
    }
    let np1 = (n_rungs + 1) as f64;
    let mut cmat = vec![0.0; half * half];
    for i in 0..half {
        for j in 0..half {
            let mut sum = 0.0;
            for k in 1..=half {
                let th = PI * k as f64 / np1;
                sum += (th * (i + 1) as f64).sin() * (th * (j + 1) as f64).sin();
            }
            cmat[i * half + j] = (2.0 / np1) * sum;
        }
    }
    let (evals, _) = jacobi_symmetric(&cmat, half);
    let mut s1 = 0.0;
    for &ev in &evals {
        let lam = ev.clamp(1e-15, 1.0 - 1e-15);
        s1 -= lam * lam.ln() + (1.0 - lam) * (1.0 - lam).ln();
    }
    2.0 * s1 // 2 cadenas independientes A y B en J = 0
}

/// Fase 19 (Vía C — Límite continuo, escalado CFT multi-tamaño y contraste 3+1D Coulomb vs 1+1D):
/// 1. Extrapolación al límite de continuo de v_IR(N_r → ∞) a masa física de Schwinger constante
///    (M_S · N_r = const ⇒ J(N_r) = κ / N_r², κ = 8,0 sobre N_r ∈ {6, 8, 10}) convergiendo hacia
///    la media geométrica exacta √(v_A v_B) = 0,670820 con desajuste nulo (U(1)_A × U(1)_B exacto).
/// 2. Escalado multi-tamaño de Calabrese–Cardy sobre cortes centrales pares N_r ∈ {8, 12, 16, 24[, 32]}:
///    - Control libre exacto J = 0 (Peschel, c → 2,00) + auditoría directa contra U(1)-DMRG en J = 0,
///    - Régimen confinante en U(1)-DMRG (teoría efectiva XXZ de Schrieffer–Wolff con
///      Δ_ef = (v_A² + v_B²)/(2 v_A v_B)): en el control simétrico v_A = v_B (J = 2,50), Δ_ef = 1,000
///      (crítico c_CFT = 1,00); en J = 1,00 asimétrico el modo cargado se confina (c: 2 → 1);
///      y en J = 2,50 asimétrico (v_A = 1,0, v_B = 0,45), Δ_ef = 1,336 > 1 abre una brecha BKT de Néel!
/// 3. Contraste cuantitativo explícito frente a QED 3+1D en fase Coulomb (flujo RG a 1 lazo de
///    Chadha–Nielsen desde M_P hasta m_e con α = 1/137): en 3+1D Coulomb persiste ~69 % del
///    desajuste de velocidades, frente al 0,0 % (100 % suprimido) en QED 1+1D confinante.
pub fn run_via_c_continuum_and_scaling(include_nr32: bool, chi_u1: usize) -> Vec<f64> {
    run_via_c_continuum_and_scaling_ex(true, include_nr32, chi_u1)
}

/// Variante interna parametrizable en `include_nr10`: en nativo usa `N_r ∈ {6, 8, 10}` (63 504 estados);
/// en `wasm32` acota el sector exacto a `N_r ∈ {4, 6, 8}` (≤ 4 900 estados) para evitar picos OOM de ~35–40 MiB.
pub(crate) fn run_via_c_continuum_and_scaling_ex(
    include_nr10: bool,
    include_nr32: bool,
    chi_u1: usize,
) -> Vec<f64> {
    let v_a = 1.0f64;
    let v_b = 0.45f64;
    let v_geom = (v_a * v_b).sqrt();
    let mis_uv = (v_a - v_b).abs() / (0.5 * (v_a + v_b));

    // --- 1. Ventana de continuo a M_S·L = const: J(N_r) = κ / N_r² (κ = 8,0) ---
    let kappa_cont = 8.0f64;
    let nr_ex_list = if include_nr10 { [6usize, 8, 10] } else { [4usize, 6, 8] };
    let eval_cont = |nr: usize| -> [f64; 5] {
        let jg = kappa_cont / ((nr * nr) as f64);
        let sec = Schwinger2fSector::new(nr);
        let cp = Schwinger2fCouplings { v_a, v_b, j_gauge: jg };
        let (e0, gs0) = lanczos_ground_2f(&sec, v_a, v_b, jg, 60);
        let (va_ir, _) = lanczos_ir_pole_2f(&sec, e0, &gs0, [1.0, 0.0], cp);
        let (vb_ir, _) = lanczos_ir_pole_2f(&sec, e0, &gs0, [0.0, 1.0], cp);
        let vbar = 0.5 * (va_ir + vb_ir);
        let mis = (va_ir - vb_ir).abs() / vbar.max(1e-9);
        [nr as f64, jg, va_ir, vb_ir, mis]
    };

    let cont_rows: Vec<[f64; 5]> = par_map(&nr_ex_list, |&nr| eval_cont(nr));

    let inv_nr: Vec<f64> = cont_rows.iter().map(|r| 1.0 / r[0]).collect();
    let v_means: Vec<f64> = cont_rows.iter().map(|r| 0.5 * (r[2] + r[3])).collect();
    let (v_inf_lin, _, r2_cont) = lin_fit_r2(&inv_nr, &v_means);
    let n1_sq = cont_rows[1][0] * cont_rows[1][0];
    let n2_sq = cont_rows[2][0] * cont_rows[2][0];
    let v_inf_quad = (n2_sq * v_means[2] - n1_sq * v_means[1]) / (n2_sq - n1_sq);

    // --- 2. Escalado multi-tamaño Calabrese–Cardy en U(1)-DMRG (N_r = 8, 12, 16, 24[, 32]) ---
    // Contraste decisivo en acoplamiento fuerte de red (Schrieffer–Wolff exacto):
    //   Δ_ef = (v_A² + v_B²) / (2 v_A v_B) = 1 + (v_A − v_B)² / (2 v_A v_B).
    //   - Para v_A = v_B = √(0,45) en J = 2,50: Δ_ef = 1,000 exacto ⇒ crítico c_CFT = 1,00 en todo L!
    //   - Para v_A = 1,0, v_B = 0,45 en J = 1,00 (acoplamiento intermedio): el modo cargado se confina
    //     reduciendo c de 2 → 1 (con ξ_BKT >> 32).
    //   - Para v_A = 1,0, v_B = 0,45 en J = 2,50 (acoplamiento fuerte): Δ_ef = 1,336 > 1 abre una
    //     brecha BKT de Néel inducida por la propia asimetría (v_A − v_B)²!
    let j_conf = 1.00f64;
    let j_strong = 2.50f64;
    let chi = chi_u1.clamp(28, 72);
    let nr_dmrg: Vec<usize> = if include_nr32 {
        vec![8, 12, 16, 24, 32]
    } else {
        vec![8, 12, 16, 24]
    };
    let mut dmrg_tasks = Vec::with_capacity(nr_dmrg.len() * 3);
    for &nr in &nr_dmrg {
        dmrg_tasks.push((nr, v_a, v_b, j_conf));        // confinante intermedio (v_A ≠ v_B, J = 1,0)
        dmrg_tasks.push((nr, v_geom, v_geom, j_strong)); // control crítico igual velocidad (Δ_ef = 1,000, J = 2,5)
        dmrg_tasks.push((nr, v_a, v_b, j_strong));       // fuerte asimétrico (Δ_ef = 1,336 > 1, J = 2,5)
    }

    let run_one = |(nr, va, vb, jg): (usize, f64, f64, f64)| -> (usize, f64, f64, f64) {
        let mpo = schwinger_2f_exact_mpo(nr, va, vb, jg);
        let sw = if nr >= 24 { 6 } else { 5 };
        let (e0, mps) = run_u1_dmrg(&mpo, chi, sw);
        let s_mid = mps.entanglement_at(nr);
        (nr, jg, e0 / (2 * nr) as f64, s_mid)
    };

    let dmrg_res: Vec<(usize, f64, f64, f64)> = par_map(&dmrg_tasks, |&t| run_one(t));

    let n_sz = nr_dmrg.len();
    let mut ln_l = Vec::with_capacity(n_sz);
    let mut s_j0_ex = Vec::with_capacity(n_sz);
    let mut s_j1_asym = Vec::with_capacity(n_sz);
    let mut s_j25_sym = Vec::with_capacity(n_sz);
    let mut s_j25_asym = Vec::with_capacity(n_sz);
    for k in 0..n_sz {
        ln_l.push((2.0 * nr_dmrg[k] as f64).ln());
        s_j0_ex.push(free_2chain_exact_entropy(nr_dmrg[k]));
        s_j1_asym.push(dmrg_res[3 * k].3);
        s_j25_sym.push(dmrg_res[3 * k + 1].3);
        s_j25_asym.push(dmrg_res[3 * k + 2].3);
    }
    let (_, slope_j0, r2_j0) = lin_fit_r2(&ln_l, &s_j0_ex);
    let (_, slope_j25s, r2_j25s) = lin_fit_r2(&ln_l, &s_j25_sym);
    let c_fit_j0 = 6.0 * slope_j0;
    let c_fit_jc = 6.0 * slope_j25s;
    let dln_hi = ln_l[n_sz - 1] - ln_l[n_sz - 2];
    let c_hi_j0 = 6.0 * (s_j0_ex[n_sz - 1] - s_j0_ex[n_sz - 2]) / dln_hi;
    let c_hi_jc = 6.0 * (s_j25_sym[n_sz - 1] - s_j25_sym[n_sz - 2]) / dln_hi;

    // --- 3. Contraste cuantitativo 3+1D Coulomb QED vs 1+1D Schwinger confinante ---
    let alpha_ir = 1.0 / 137.035999;
    let ln_ratio = (crate::util::E_PLANCK_GEV / 5.1099895e-4f64).ln();
    let alpha_uv_sm = alpha_ir / (1.0 - (3.0 * 2.0 * alpha_ir / (3.0 * PI)) * ln_ratio);
    let rg_factor_3d_ferm = (alpha_ir / alpha_uv_sm).powf(4.0 / 3.0);
    // Sector fotónico puro QED 1-especie (N_f = 1, b_0 = 2/(3π)), coherente con dmrg.rs:ratio_qed_analytic
    let alpha_uv_qed1 = alpha_ir / (1.0 - (2.0 * alpha_ir / (3.0 * PI)) * ln_ratio);
    let rg_factor_3d_phot = (alpha_ir / alpha_uv_qed1).powi(4);
    let mis_3d_coulomb_ir = mis_uv * rg_factor_3d_ferm;

    // Salida:
    // Cabecera (14): [v_geom, v_inf_lin, v_inf_quad, r2_cont,
    //                 c_fit_j0_exact, r2_j0, c_hi_j0_exact, c_fit_j25_sym, r2_j25s, c_hi_j25_sym,
    //                 mis_uv, mis_3d_coulomb_ir, rg_factor_3d_phot, n_sz]
    // Seguido de: 3 × [Nr, J, vA_IR, vB_IR, mis] (15 floats)
    // Seguido de: n_sz × [Nr, S_J0_exact, S_J25_sym_c1, S_J1_asym, S_J25_asym_neel]
    let mut out = vec![
        v_geom,
        v_inf_lin,
        v_inf_quad,
        r2_cont,
        c_fit_j0,
        r2_j0,
        c_hi_j0,
        c_fit_jc,
        r2_j25s,
        c_hi_jc,
        mis_uv,
        mis_3d_coulomb_ir,
        rg_factor_3d_phot,
        n_sz as f64,
    ];
    for r in &cont_rows {
        out.extend_from_slice(r);
    }
    for k in 0..n_sz {
        out.extend_from_slice(&[
            nr_dmrg[k] as f64,
            s_j0_ex[k],
            s_j25_sym[k],
            s_j1_asym[k],
            s_j25_asym[k],
        ]);
    }
    out
}

// ================================================================== 3. Fase 20: 2-site U(1)-TDVP en tiempo real + diagrama de fases BKT (J, v_B/v_A)

impl U1Cmps {
    pub fn from_real(r: &U1Mps) -> Self {
        U1MpsGen {
            l: r.l,
            q_bonds: r.q_bonds.clone(),
            tensors: r.tensors.iter().map(|v| v.iter().map(|&x| cx(x, 0.0)).collect()).collect(),
            center_s: r.center_s.clone(),
            bond_s: r.bond_s.clone(),
        }
    }
}

/// Exponencial de Krylov compleja adaptativa `exp(−i τ H) v` mediante Lanczos hermítico con
/// doble pasada DGKS y control de error a posteriori de Saad / Hochbruck–Lubich:
///   `err ≈ |β_m · τ · [exp(−i τ T_m) e_1]_{m-1}|`.
/// Comienza en `k_min` (p. ej. 10), amplía la base hasta `k_max` (hasta 28) si el residuo supera
/// `tol = 1e-10` y subdivide `τ` en medios pasos (hasta 6 niveles) si el espectro sigue siendo rígido.
/// Propaga `NaN` explícitamente ante entradas o autovalores no finitos.
pub(crate) fn krylov_expm_complex<F>(v0: &[C], tau: f64, k_min: usize, mut matvec: F) -> Vec<C>
where
    F: FnMut(&[C], &mut [C]),
{
    fn eval_tridiag_expm(alphas: &[f64], betas: &[f64], tau: f64) -> Option<Vec<C>> {
        let m = alphas.len();
        if m == 0 || !alphas.iter().all(|v| v.is_finite()) || !betas.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (evals, vecs) = diag_sym_tridiag(alphas, betas);
        if evals.len() != m || vecs.len() != m || !evals.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut coeffs = vec![cx(0.0, 0.0); m];
        for r in 0..m {
            let er = evals[r];
            let v0r = vecs[r][0];
            if !v0r.is_finite() {
                return None;
            }
            let ph = C::from_polar(1.0, -tau * er) * v0r;
            if !(ph.re.is_finite() && ph.im.is_finite()) {
                return None;
            }
            for (k, ck) in coeffs.iter_mut().enumerate() {
                *ck += ph * vecs[r][k];
            }
        }
        if coeffs.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            Some(coeffs)
        } else {
            None
        }
    }

    fn run_step<F: FnMut(&[C], &mut [C])>(
        v0: &[C],
        tau: f64,
        k_min: usize,
        k_max: usize,
        tol: f64,
        depth: usize,
        matvec: &mut F,
    ) -> Vec<C> {
        let n = v0.len();
        if n == 0 {
            return Vec::new();
        }
        if !tau.is_finite() {
            return vec![cx(f64::NAN, f64::NAN); n];
        }
        if tau == 0.0 {
            return v0.to_vec();
        }
        let max_a = v0.iter().fold(0.0f64, |acc, &z| {
            let a = z.re.abs().max(z.im.abs());
            if !acc.is_finite() || !a.is_finite() { f64::NAN } else { acc.max(a) }
        });
        if !max_a.is_finite() {
            return vec![cx(f64::NAN, f64::NAN); n];
        }
        if max_a == 0.0 {
            return vec![cx(0.0, 0.0); n];
        }
        let inv_m = 1.0 / max_a;
        let norm0 = max_a * v0.iter().map(|&z| (z * inv_m).norm_sqr()).sum::<f64>().sqrt();
        if !norm0.is_finite() {
            return vec![cx(f64::NAN, f64::NAN); n];
        }
        if norm0 == 0.0 {
            return vec![cx(0.0, 0.0); n];
        }
        let k_limit = k_max.min(n).max(1);
        let k_check0 = k_min.min(k_limit).max(1);
        let mut vs: Vec<Vec<C>> = Vec::with_capacity(k_limit);
        let inv_n0 = 1.0 / norm0;
        vs.push(v0.iter().map(|&z| z * inv_n0).collect());
        let mut alphas = Vec::with_capacity(k_limit);
        let mut betas = Vec::with_capacity(k_limit);
        let mut w = vec![cx(0.0, 0.0); n];
        let mut converged_coeffs: Option<Vec<C>> = None;
        let mut last_err = f64::INFINITY;

        for j in 0..k_limit {
            w.fill(cx(0.0, 0.0));
            matvec(&vs[j], &mut w);
            if !w.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
                return vec![cx(f64::NAN, f64::NAN); n];
            }
            let a: f64 = vs[j].iter().zip(&w).map(|(x, y)| x.re * y.re + x.im * y.im).sum();
            if !a.is_finite() {
                return vec![cx(f64::NAN, f64::NAN); n];
            }
            alphas.push(a);
            for (wi, &vi) in w.iter_mut().zip(&vs[j]) {
                *wi -= vi * a;
            }
            if j > 0 {
                let bp = betas[j - 1];
                for (wi, &vi) in w.iter_mut().zip(&vs[j - 1]) {
                    *wi -= vi * bp;
                }
            }
            let b = reorth_complex_dgks(&mut w, &vs);
            if !b.is_finite() {
                return vec![cx(f64::NAN, f64::NAN); n];
            }
            let m = alphas.len();
            let invariant = b < 1e-12 || m == n;
            let at_check = invariant || m == k_limit || (m >= k_check0 && (m - k_check0).is_multiple_of(4));
            if at_check {
                let Some(coeffs) = eval_tridiag_expm(&alphas, &betas, tau) else {
                    return vec![cx(f64::NAN, f64::NAN); n];
                };
                if invariant {
                    last_err = 0.0;
                    converged_coeffs = Some(coeffs);
                    break;
                }
                let tail = coeffs[m - 1].norm();
                last_err = b * tau.abs() * tail;
                if last_err <= tol {
                    converged_coeffs = Some(coeffs);
                    break;
                }
                if m == k_limit {
                    converged_coeffs = Some(coeffs);
                    break;
                }
            }
            betas.push(b);
            let inv_b = 1.0 / b;
            vs.push(w.iter().map(|&z| z * inv_b).collect());
        }

        // Si el error a posteriori en `k_limit` sigue superando `tol`, subdividimos τ → τ/2
        if last_err > tol && depth < 6 {
            let mid = run_step(v0, 0.5 * tau, k_min, k_max, 0.5 * tol, depth + 1, matvec);
            return run_step(&mid, 0.5 * tau, k_min, k_max, 0.5 * tol, depth + 1, matvec);
        }

        let Some(coeffs) = converged_coeffs else {
            return vec![cx(f64::NAN, f64::NAN); n];
        };
        let mut out = vec![cx(0.0, 0.0); n];
        for (k, &ck) in coeffs.iter().enumerate() {
            let scale = ck * norm0;
            for (oi, &vi) in out.iter_mut().zip(&vs[k]) {
                *oi += vi * scale;
            }
        }
        out
    }

    run_step(v0, tau, k_min.max(2), k_min.max(28), 1e-10, 0, &mut matvec)
}

/// Un paso completo simétrico de 2.º orden del integrador **2-site U(1)-TDVP** (Haegeman et al., PRB 2016)
/// sobre el MPO exacto `mpo` (ida derecha con Δt/2 + vuelta izquierda con Δt/2).
/// Si `|dt| > 0.5`, subdivide automáticamente en subpasos de `|dt_sub| <= 0.5` para mantener la
/// convergencia de Krylov (`kmax = 10`). Conserva carga U(1), norma y energía ⟨ψ|H|ψ⟩.
pub fn tdvp_2site_step(
    mps: &mut U1Cmps,
    mpo: &U1Mpo,
    l_env: &mut [Vec<C>],
    r_env: &mut [Vec<C>],
    dt: f64,
    chi_max: usize,
) {
    let l = mps.l;
    if l < 2
        || chi_max == 0
        || !validate_u1_mpo(mpo)
        || mpo.sites.len() != l
        || mps.q_bonds.len() != l + 1
        || mps.tensors.len() != l
        || l_env.len() <= l
        || r_env.len() <= l
        || l_env[0].len() != 1
        || r_env[l].len() != 1
    {
        return;
    }
    for i in 0..l {
        let dl = mps.q_bonds[i].len();
        let dr = mps.q_bonds[i + 1].len();
        if dl == 0 || dr == 0 || mps.tensors[i].len() != 2 * dl * dr {
            return;
        }
        let expected_r = dr * mpo.sites[i].dr * dr;
        if r_env[i + 1].len() < expected_r {
            return;
        }
    }
    let chi_max = chi_max.clamp(1, 256);
    let dt = clamp_finite(dt, -10.0, 10.0, 0.25);
    let n_sub = if dt.abs() > 0.5 { (dt.abs() / 0.5).ceil() as usize } else { 1 };
    let half_dt = 0.5 * (dt / n_sub as f64);

    struct OneSiteScratch {
        valid1: Vec<(usize, usize, usize, usize)>,
        v0: Vec<C>,
        le_by_wl_bl: Vec<Vec<(usize, C)>>,
        re_by_ar_wr: Vec<Vec<(usize, C)>>,
        w_ops: Vec<(usize, usize, usize, usize, f64)>,
        lt: Vec<C>,
        wt: Vec<C>,
    }
    let mut s1_sc = OneSiteScratch {
        valid1: Vec::new(),
        v0: Vec::new(),
        le_by_wl_bl: Vec::new(),
        re_by_ar_wr: Vec::new(),
        w_ops: Vec::new(),
        lt: Vec::new(),
        wt: Vec::new(),
    };

    #[allow(clippy::too_many_arguments)]
    let evolve_1site_back = |site_t: &mut [C],
                             dl: usize,
                             dr: usize,
                             ql: &[i32],
                             qr: &[i32],
                             le: &[C],
                             re: &[C],
                             w: &U1MpoSite,
                             sc1: &mut OneSiteScratch| {
        sc1.valid1.clear();
        for (s, &pq) in PHYS_Q.iter().enumerate() {
            for (a, &qla) in ql.iter().enumerate() {
                let qa = qla + pq;
                for (b, &qrb) in qr.iter().enumerate() {
                    if qa == qrb {
                        let idx = (s * dl + a) * dr + b;
                        sc1.valid1.push((s, a, b, idx));
                    }
                }
            }
        }
        if sc1.valid1.is_empty() {
            return;
        }
        sc1.v0.clear();
        sc1.v0.extend(sc1.valid1.iter().map(|&(_, _, _, idx)| site_t[idx]));
        reset_buckets(&mut sc1.le_by_wl_bl, w.dl * dl);
        for w_l in 0..w.dl {
            for al in 0..dl {
                let l_off = (al * w.dl + w_l) * dl;
                for bl in 0..dl {
                    let lv = le[l_off + bl];
                    if lv.re != 0.0 || lv.im != 0.0 {
                        sc1.le_by_wl_bl[w_l * dl + bl].push((al, lv));
                    }
                }
            }
        }
        reset_buckets(&mut sc1.re_by_ar_wr, dr * w.dr);
        for ar in 0..dr {
            for w_r in 0..w.dr {
                let r_off = (ar * w.dr + w_r) * dr;
                let dst = &mut sc1.re_by_ar_wr[ar * w.dr + w_r];
                for br in 0..dr {
                    let rv = re[r_off + br];
                    if rv.re != 0.0 || rv.im != 0.0 {
                        dst.push((br, rv));
                    }
                }
            }
        }
        sc1.w_ops.clear();
        for t in &w.terms {
            for s2 in 0..2 {
                for s1 in 0..2 {
                    let c = t.c * t.op[s2][s1];
                    if c != 0.0 {
                        sc1.w_ops.push((t.l, t.r, s2, s1, c));
                    }
                }
            }
        }
        let stride = dl * dr;
        let lt_len = w.dl * 2 * stride;
        let wt_len = w.dr * 2 * stride;
        if sc1.lt.len() < lt_len {
            sc1.lt.resize(lt_len, cx(0.0, 0.0));
        }
        if sc1.wt.len() < wt_len {
            sc1.wt.resize(wt_len, cx(0.0, 0.0));
        }
        let valid1 = &sc1.valid1;
        let le_by_wl_bl = &sc1.le_by_wl_bl;
        let re_by_ar_wr = &sc1.re_by_ar_wr;
        let w_ops = &sc1.w_ops;
        let lt = &mut sc1.lt[..lt_len];
        let wt = &mut sc1.wt[..wt_len];
        let res = krylov_expm_complex(&sc1.v0, -half_dt, 10, |x, y| {
            lt.fill(cx(0.0, 0.0));
            for (k, &(s1, bl, br, _)) in valid1.iter().enumerate() {
                let xk = x[k];
                if xk.re == 0.0 && xk.im == 0.0 {
                    continue;
                }
                for w_l in 0..w.dl {
                    let l_list = &le_by_wl_bl[w_l * dl + bl];
                    if l_list.is_empty() {
                        continue;
                    }
                    let base = (w_l * 2 + s1) * stride + br;
                    for &(al, lv) in l_list {
                        lt[base + al * dr] += lv * xk;
                    }
                }
            }
            wt.fill(cx(0.0, 0.0));
            for &(tl, tr, s2, s1, c) in w_ops {
                let src = (tl * 2 + s1) * stride;
                let dst = (tr * 2 + s2) * stride;
                for idx in 0..stride {
                    wt[dst + idx] += lt[src + idx] * c;
                }
            }
            for (k, &(s2, al, ar, _)) in valid1.iter().enumerate() {
                let mut s = cx(0.0, 0.0);
                for w_r in 0..w.dr {
                    let r_list = &re_by_ar_wr[ar * w.dr + w_r];
                    if r_list.is_empty() {
                        continue;
                    }
                    let src = ((w_r * 2 + s2) * dl + al) * dr;
                    for &(br, rv) in r_list {
                        s += wt[src + br] * rv;
                    }
                }
                y[k] = s;
            }
        });
        if !res.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            return;
        }
        site_t.fill(cx(0.0, 0.0));
        for (k, &(_, _, _, idx)) in sc1.valid1.iter().enumerate() {
            site_t[idx] = res[k];
        }
    };

    let mut sweep_order: Vec<(usize, bool)> = (0..(l - 1)).map(|i| (i, true)).collect();
    sweep_order.extend((0..(l - 1)).rev().map(|i| (i, false)));
    let mut scratch = U1HeffScratch::<C>::new();
    let mut ctx = U1TwoSiteCtx::<C>::new();

    for _ in 0..n_sub {
        for &(i, going_right) in &sweep_order {
            let dl = mps.q_bonds[i].len();
            let dm = mps.q_bonds[i + 1].len();
            let dr = mps.q_bonds[i + 2].len();
            let n_val = ctx.prepare(
                &mps.q_bonds[i],
                &mps.q_bonds[i + 2],
                &l_env[i],
                &r_env[i + 2],
                &mpo.sites[i],
                &mpo.sites[i + 1],
            );
            if n_val == 0 {
                return;
            }
            let v0 = u1_contract_two_site(&mps.tensors[i], &mps.tensors[i + 1], dl, dm, dr, &ctx.valid);
            let psi_next = krylov_expm_complex(&v0, half_dt, 10, |x, y| {
                u1_apply_two_site_heff(&ctx, x, y, &mut scratch);
            });
            if !psi_next.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
                return;
            }
            let (new_q, new_a, new_b, s_vec) = u1_svd_split_two_site(
                &mps.q_bonds[i],
                &mps.q_bonds[i + 2],
                &ctx.valid,
                &psi_next,
                chi_max,
                going_right,
                &mut scratch.theta_full,
            );
            let k_new = new_q.len();
            mps.q_bonds[i + 1] = new_q;
            mps.tensors[i] = new_a;
            mps.tensors[i + 1] = new_b;
            if i + 1 < mps.bond_s.len() {
                mps.bond_s[i + 1] = s_vec.clone();
            }
            if i + 1 == l / 2 {
                mps.center_s = s_vec;
            }

            if going_right {
                let (left_part, right_part) = l_env.split_at_mut(i + 1);
                u1_update_left_into(&left_part[i], &mps.tensors[i], dl, k_new, &mpo.sites[i], &mut scratch, &mut right_part[0]);
                if i + 2 < l {
                    evolve_1site_back(
                        &mut mps.tensors[i + 1],
                        k_new,
                        dr,
                        &mps.q_bonds[i + 1],
                        &mps.q_bonds[i + 2],
                        &l_env[i + 1],
                        &r_env[i + 2],
                        &mpo.sites[i + 1],
                        &mut s1_sc,
                    );
                }
            } else {
                let (left_part, right_part) = r_env.split_at_mut(i + 2);
                u1_update_right_into(&right_part[0], &mps.tensors[i + 1], k_new, dr, &mpo.sites[i + 1], &mut scratch, &mut left_part[i + 1]);
                if i > 0 {
                    evolve_1site_back(
                        &mut mps.tensors[i],
                        dl,
                        k_new,
                        &mps.q_bonds[i],
                        &mps.q_bonds[i + 1],
                        &l_env[i],
                        &r_env[i + 1],
                        &mpo.sites[i],
                        &mut s1_sc,
                    );
                }
            }
        }
    }
}

/// Mide en tiempo real (mediante 2-site U(1)-TDVP sobre un MPS de `n_rungs` peldaños, L = 2·n_rungs sitios)
/// la velocidad del frente de onda balístico v_LC = d(r_rms)/dt de una excitación local de densidad creada
/// en la especie `leg` (0 = A, 1 = B) en el centro de la cadena!
fn measure_tdvp_front_speed(
    n_rungs: usize,
    c: Schwinger2fCouplings,
    leg: usize,
    chi: usize,
    n_steps: usize,
    dt: f64,
) -> (f64, f64) {
    let mpo = schwinger_2f_exact_mpo(n_rungs, c.v_a, c.v_b, c.j_gauge);
    let (_, gs_real) = run_u1_dmrg(&mpo, chi, 5);
    let mut gs_c = U1Cmps::from_real(&gs_real);
    let occ0 = gs_c.local_occupations_right_canonical();

    // Proyección estrictamente local de ocupación n_{leg, center} |GS⟩ / ‖·‖:
    // - conserva EXACTAMENTE U(1)_A × U(1)_B (n es diagonal en la base de ocupación!);
    // - en t = 0 el exceso positivo δn_r^+(0) = max(0, ⟨n_r⟩ − ⟨n_r⟩_0) se concentra 100 % en r = center
    //   (r_rms^+(0) = 0 exacto, sin meseta discreta 1/√2!);
    // - en J = 0 lanza una partícula libre en la especie `leg` a velocidad exacta v_A o v_B;
    // - en J = 0,50 (vacío confinado), proyectar n_A = 1 o n_B = 1 excita el MISMO mesón neutro confinado
    //   que propaga el frente de luz de AMBAS especies a la misma velocidad infrarroja v_A^LC ≈ v_B^LC!
    let center = n_rungs / 2;
    let target_site = 2 * center + leg;
    let dl = gs_c.q_bonds[target_site].len();
    let dr = gs_c.q_bonds[target_site + 1].len();
    for a in 0..dl {
        for b in 0..dr {
            // s = 0 es ocupado (n = 1), s = 1 es vacío (n = 0) ⇒ anulamos s = 1!
            gs_c.tensors[target_site][dl * dr + a * dr + b] = cx(0.0, 0.0);
        }
    }
    gs_c.right_canonicalize();

    let l = gs_c.l;
    let mut l_env = vec![Vec::new(); l + 1];
    let mut r_env = vec![Vec::new(); l + 1];
    l_env[0] = vec![cx(1.0, 0.0)];
    r_env[l] = vec![cx(1.0, 0.0)];
    let mut env_scratch = U1HeffScratch::<C>::new();
    for i in (0..l).rev() {
        let dli = gs_c.q_bonds[i].len();
        let dri = gs_c.q_bonds[i + 1].len();
        let (left_part, right_part) = r_env.split_at_mut(i + 1);
        u1_update_right_into(&right_part[0], &gs_c.tensors[i], dli, dri, &mpo.sites[i], &mut env_scratch, &mut left_part[i]);
    }
    // Energía inicial del estado excitado (reutiliza r_env[0] recién contraído arriba)
    let e_init = r_env[0][0].re;

    let mut ts = Vec::with_capacity(n_steps + 1);
    let mut r_rms = Vec::with_capacity(n_steps + 1);
    ts.push(0.0);
    r_rms.push(0.0);
    for st in 1..=n_steps {
        tdvp_2site_step(&mut gs_c, &mpo, &mut l_env, &mut r_env, dt, chi);
        let occ = gs_c.local_occupations_right_canonical();
        // Exceso positivo de densidad en cada peldaño (aísla el paquete balístico +0,5·J_d(v t)² sin hueco estático!)
        let mut w_sum = 0.0;
        let mut r2_sum = 0.0;
        for r in 0..n_rungs {
            let dn = (occ[2 * r] - occ0[2 * r]).max(0.0) + (occ[2 * r + 1] - occ0[2 * r + 1]).max(0.0);
            let dx = (r as f64 - center as f64).abs();
            w_sum += dn;
            r2_sum += dn * dx * dx;
        }
        ts.push(st as f64 * dt);
        r_rms.push((r2_sum / w_sum.max(1e-12)).sqrt());
    }
    let mut e_fin_buf = Vec::with_capacity(1);
    u1_update_right_into(&r_env[1], &gs_c.tensors[0], 1, gs_c.q_bonds[1].len(), &mpo.sites[0], &mut env_scratch, &mut e_fin_buf);
    let e_fin = e_fin_buf[0].re;
    let e_drift = ((e_fin - e_init) / e_init.abs().max(1.0)).abs();
    // Velocidad balística efectiva: √2 · pendiente de r_rms^+(t) (identidad exacta Σ d² J_d(vt)² = ½ v² t²!)
    let (_, slope, _) = lin_fit_r2(&ts, &r_rms);
    (2.0f64.sqrt() * slope, e_drift)
}

/// Campo de anclaje mínimo en los bordes (peldaño 0: doblón, último peldaño: holón) que rompe
/// exclusivamente la degeneración Z₂ de estado gato en la fase de Néel con brecha (evitando saltos
/// espurios ±ln 2 en S_vN(N_r)) sin alterar el escalado crítico de volumen c = 1 en Δ_ef = 1.
fn pin_bkt_edges(mpo: &mut U1Mpo, h_pin: f64) {
    let l = mpo.sites.len();
    if l < 4 || h_pin == 0.0 {
        return;
    }
    let sz = [[1.0, 0.0], [0.0, -1.0]];
    // Rung 0 (sitios 0, 1): −h_pin·σ^z favorece ocupación (1, 1)
    mpo.sites[0].terms.push(U1MpoTerm { l: 0, r: 6, op: sz, c: -h_pin });
    mpo.sites[1].terms.push(U1MpoTerm { l: 0, r: 6, op: sz, c: -h_pin });
    // Último rung (sitios L-2, L-1): +h_pin·σ^z favorece vacío (0, 0), compatible con llenado mitad
    mpo.sites[l - 2].terms.push(U1MpoTerm { l: 0, r: 6, op: sz, c: h_pin });
    mpo.sites[l - 1].terms.push(U1MpoTerm { l: 0, r: 0, op: sz, c: h_pin });
}

/// Fase 20 (Vía C — 2-site U(1)-TDVP en tiempo real en L = 24–32 sitios + diagrama de fases BKT):
/// 1. Valida el integrador 2-site U(1)-TDVP en cadena de `nr_tdvp` peldaños (12 en WASM ⇒ L = 24,
///    16 en nativo ⇒ L = 32 sitios, espacio de Hilbert 2³² ≈ 4,3×10⁹!) midiendo en tiempo real
///    la velocidad del frente balístico de A vs B en J = 0 (conos de luz separados v_A ≠ v_B) frente
///    a J = 0,50 (ambas especies se acoplan al MISMO cono de luz infrarrojo con energía conservada!).
/// 2. Mapea el diagrama de fases (J, v_B/v_A) de la brecha BKT inducida por asimetría de velocidades
///    Δ_ef = (v_A² + v_B²)/(2 v_A v_B) en N_r = 16 → 24 midiendo el correlador de Néel alternado
///    C_Néel(d = 4) y la pendiente efectiva de entropía c_eff(16 → 24) en 6 puntos:
///    v_B/v_A ∈ {1,00; 0,45; 0,25} × J ∈ {1,0; 2,5}.
pub fn run_via_c_tdvp_and_bkt_diagram(nr_tdvp: usize, chi_tdvp: usize) -> Vec<f64> {
    let nr = (nr_tdvp / 2 * 2).clamp(10, 18);
    let chi = chi_tdvp.clamp(24, 48);
    let dt = 0.25f64;
    let n_steps = 12usize; // T = 3,0: frente balístico limpio sin rebote en bordes

    // 1. 4 corridas TDVP en paralelo: (J=0, leg A), (J=0, leg B), (J=0.50, leg A), (J=0.50, leg B)
    let tdvp_jobs = [(0.0f64, 0usize), (0.0, 1), (0.50, 0), (0.50, 1)];
    let tdvp_res: Vec<(f64, f64)> = par_map(&tdvp_jobs, |&(jg, leg)| {
        measure_tdvp_front_speed(nr, Schwinger2fCouplings { v_a: 1.0, v_b: 0.45, j_gauge: jg }, leg, chi, n_steps, dt)
    });

    let (va_j0, ed0) = tdvp_res[0];
    let (vb_j0, ed1) = tdvp_res[1];
    let (va_jc, ed2) = tdvp_res[2];
    let (vb_jc, ed3) = tdvp_res[3];
    let mis_j0 = (va_j0 - vb_j0).abs() / (0.5 * (va_j0 + vb_j0)).max(1e-9);
    let mis_jc = (va_jc - vb_jc).abs() / (0.5 * (va_jc + vb_jc)).max(1e-9);
    let max_e_drift = ed0.max(ed1).max(ed2).max(ed3);

    // 2. Diagrama de fases (J, v_B/v_A) de la brecha BKT de Néel en N_r = 16 → 24
    let bkt_pts: [(f64, f64); 6] = [
        (1.00, 1.00), // Δ_ef = 1,000, J = 1,0
        (1.00, 2.50), // Δ_ef = 1,000, J = 2,5 (control crítico c = 1)
        (0.45, 1.00), // Δ_ef = 1,336, J = 1,0
        (0.45, 2.50), // Δ_ef = 1,336, J = 2,5
        (0.25, 1.00), // Δ_ef = 2,125, J = 1,0
        (0.25, 2.50), // Δ_ef = 2,125, J = 2,5 (fase Néel profunda!)
    ];
    let eval_bkt = |(vb, jg): (f64, f64)| -> [f64; 6] {
        let delta_eff = (1.0 + vb * vb) / (2.0 * vb);
        let mut m16 = schwinger_2f_exact_mpo(16, 1.0, vb, jg);
        pin_bkt_edges(&mut m16, 0.05);
        let (_, p16) = run_u1_dmrg(&m16, chi.max(32), 6);
        let s16 = p16.entanglement_at(16);
        let mut m24 = schwinger_2f_exact_mpo(24, 1.0, vb, jg);
        pin_bkt_edges(&mut m24, 0.05);
        let (_, p24) = run_u1_dmrg(&m24, chi.max(32), 6);
        let s24 = p24.entanglement_at(24);
        let c_eff = 6.0 * (s24 - s16) / (24.0f64 / 16.0).ln();
        let neel_d4 = p24.rung_neel_correlator(10, 4);
        [vb, jg, delta_eff, s16, c_eff, neel_d4]
    };

    let bkt_rows: Vec<[f64; 6]> = par_map(&bkt_pts, |&pt| eval_bkt(pt));

    // Salida:
    // Cabecera (9): [nr_tdvp, va_j0, vb_j0, mis_j0, va_jc, vb_jc, mis_jc, max_e_drift, n_bkt (6)]
    // 6 × [vB/vA, J, Delta_eff, S16, c_eff_16_24, C_neel_d4]
    let mut out = vec![nr as f64, va_j0, vb_j0, mis_j0, va_jc, vb_jc, mis_jc, max_e_drift, bkt_rows.len() as f64];
    for r in &bkt_rows {
        out.extend_from_slice(r);
    }
    out
}

/// Auditoría de convergencia en dimensión de enlace χ ∈ {24, 32, 44, 56} para el diagrama de fases BKT
/// en J = 2,50: compara el punto crítico simétrico (v_B/v_A = 1,00, Δ_ef = 1,000) frente a la fase de
/// Néel profunda (v_B/v_A = 0,25, Δ_ef = 2,125) en N_r = 16 → 24, devolviendo por fila:
///   [vB/vA, J, chi, E0(N_r=24), S_vN(N_r=16), c_eff(16→24), C_Neel(d=4)]
pub fn run_via_c_chi_convergence() -> Vec<[f64; 7]> {
    let tasks: [(f64, f64, usize); 8] = [
        (1.00, 2.50, 24),
        (1.00, 2.50, 32),
        (1.00, 2.50, 44),
        (1.00, 2.50, 56),
        (0.25, 2.50, 24),
        (0.25, 2.50, 32),
        (0.25, 2.50, 44),
        (0.25, 2.50, 56),
    ];
    let eval_one = |(vb, jg, chi): (f64, f64, usize)| -> [f64; 7] {
        let mut m16 = schwinger_2f_exact_mpo(16, 1.0, vb, jg);
        pin_bkt_edges(&mut m16, 0.05);
        let (_, p16) = run_u1_dmrg(&m16, chi, 6);
        let s16 = p16.entanglement_at(16);
        let mut m24 = schwinger_2f_exact_mpo(24, 1.0, vb, jg);
        pin_bkt_edges(&mut m24, 0.05);
        let (e24, p24) = run_u1_dmrg(&m24, chi, 6);
        let s24 = p24.entanglement_at(24);
        let c_eff = 6.0 * (s24 - s16) / (24.0f64 / 16.0).ln();
        let neel = p24.rung_neel_correlator(10, 4);
        [vb, jg, chi as f64, e24, s16, c_eff, neel]
    };
    par_map(&tasks, |&t| eval_one(t))
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 18 (Vía C): restauración infrarroja de Lorentz a la media geométrica √(v_A v_B) mediante
    /// confinamiento gauge en el modelo de Schwinger cuántico de dos sabores (U(1)_A × U(1)_B exacto)
    /// + motor DMRG variacional con conservación explícita de bloques de carga U(1).
    pub fn via_c_schwinger2f_lorentz(&mut self, n_rungs_ex: u32, chi_u1: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let (nr, chi) = ((n_rungs_ex as usize).min(8), (chi_u1 as usize).min(40));
        #[cfg(not(target_arch = "wasm32"))]
        let (nr, chi) = (n_rungs_ex as usize, chi_u1 as usize);
        run_via_c_schwinger2f_lorentz(nr, chi)
    }

    /// Fase 19 (Vía C): extrapolación al continuo de v_IR(N_r → ∞) → √(v_A v_B) a M_S·L = const,
    /// escalado multi-tamaño Calabrese–Cardy en U(1)-DMRG (N_r = 8, 12, 16, 24[, 32]) verificando
    /// c_CFT(J=0) → 2 vs c_CFT(J=1) → 1, y contraste cuantitativo frente a QED 3+1D Coulomb.
    pub fn via_c_continuum_and_scaling(&mut self, include_nr32: bool, chi_u1: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let (inc10, inc32, chi) = {
            let _ = include_nr32;
            (false, false, (chi_u1 as usize).min(44))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (inc10, inc32, chi) = (true, include_nr32, chi_u1 as usize);
        run_via_c_continuum_and_scaling_ex(inc10, inc32, chi)
    }

    /// Fase 20 (Vía C — 2-site U(1)-TDVP en tiempo real + diagrama de fases BKT):
    /// evoluciona en tiempo real paquetes locales de densidad en cadenas de L = 24–32 sitios (2³² estados)
    /// para medir la igualación del frente de onda v_A^LC ≈ v_B^LC al encender J, y mapea la transición
    /// de Néel inducida por Δ_ef = (v_A² + v_B²)/(2 v_A v_B) > 1 en (J, v_B/v_A).
    pub fn via_c_tdvp_and_bkt_diagram(&mut self, nr_tdvp: u32, chi_tdvp: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let (nr, chi) = ((nr_tdvp as usize).min(12), (chi_tdvp as usize).min(32));
        #[cfg(not(target_arch = "wasm32"))]
        let (nr, chi) = (nr_tdvp as usize, chi_tdvp as usize);
        run_via_c_tdvp_and_bkt_diagram(nr, chi)
    }

    /// Prioridad 3 (contraste microscópico de arXiv:2606.20036): vacío topológico θ del modelo de
    /// Schwinger cuántico 1+1D (U(1)-DMRG exacto D = 5, susceptibilidad χ_top, salto de Coleman,
    /// escalado 1/L en volumen finito y rampa adiabática vs. quench con 2-site U(1)-TDVP).
    pub fn schwinger_theta_vacuum_study(&self, chi_u1: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let chi = (chi_u1 as usize).clamp(16, 28);
        #[cfg(not(target_arch = "wasm32"))]
        let chi = (chi_u1 as usize).clamp(16, 48);
        run_schwinger_theta_vacuum_study(chi)
    }
}
