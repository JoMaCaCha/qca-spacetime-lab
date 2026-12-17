//! Motor MPS/MPO con conservación explícita de bloques de carga U(1), contracción factorizada
//! de H_eff sin BTreeMap y DMRG variacional de dos sitios con workspaces reutilizables.

use crate::linalg::{
    lanczos_real_ground_into, lq_complex_thin, lq_real_thin, qr_complex_thin, qr_real_thin,
    svd_complex_tall_into, svd_real_tall_into, LanczosWorkspace, SvdWorkspace,
};
use crate::rng::SplitMix64;
use crate::spinor::cx;
use crate::sun::C;
use std::ops::{Add, AddAssign, Mul, Sub};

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

// ================================================================== 2. MPO exacto D = 7 de Schwinger 2 sabores + DMRG U(1) por bloques

/// Valida los invariantes estructurales y numéricos de un `U1Mpo` antes de contraerlo en DMRG/TDVP.
pub(super) fn validate_u1_mpo(mpo: &U1Mpo) -> bool {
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

/// Escalar genérico (real `f64` para DMRG o complejo `C` para 2-site TDVP) que permite unificar
/// toda la maquinaria de bloques U(1) (entornos MPO, H_eff factorizado, SVD/LQ por sector de carga,
/// canónica derecha y observadores) sin duplicar código entre `U1Mps` y `U1Cmps`.
pub trait MpsScalar: Copy + PartialEq + Add<Output = Self> + AddAssign + Sub<Output = Self> + Mul<Output = Self> {
    fn zero() -> Self;
    fn one() -> Self;
    fn nan() -> Self;
    fn is_zero(self) -> bool;
    fn conj(self) -> Self;
    fn scale_real(self, s: f64) -> Self;
    fn div_real(self, s: f64) -> Self;
    fn real_part(self) -> f64;
    fn is_finite(self) -> bool;
    fn abs_max(self) -> f64;
    fn norm_sqr(self) -> f64;
    fn svd_tall_into(
        mat: &[Self],
        m: usize,
        n: usize,
        ws: &mut SvdWorkspace<Self>,
        u: &mut Vec<Self>,
        s: &mut Vec<f64>,
        vh: &mut Vec<Self>,
    );
    fn lq_thin(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<Self>);
    fn qr_thin(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<Self>);
    fn slice_norm(v: &[Self]) -> f64;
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
    fn nan() -> Self {
        f64::NAN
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
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline(always)]
    fn abs_max(self) -> f64 {
        self.abs()
    }
    #[inline(always)]
    fn norm_sqr(self) -> f64 {
        self * self
    }
    fn svd_tall_into(
        mat: &[Self],
        m: usize,
        n: usize,
        ws: &mut SvdWorkspace<Self>,
        u: &mut Vec<Self>,
        s: &mut Vec<f64>,
        vh: &mut Vec<Self>,
    ) {
        svd_real_tall_into(mat, m, n, ws, u, s, vh);
    }
    fn lq_thin(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<Self>) {
        lq_real_thin(mat, m, n)
    }
    fn qr_thin(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<Self>) {
        qr_real_thin(mat, m, n)
    }
    fn slice_norm(v: &[Self]) -> f64 {
        crate::util::scaled_norm_f64(v)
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
    fn nan() -> Self {
        cx(f64::NAN, f64::NAN)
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
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    #[inline(always)]
    fn abs_max(self) -> f64 {
        self.re.abs().max(self.im.abs())
    }
    #[inline(always)]
    fn norm_sqr(self) -> f64 {
        C::norm_sqr(&self)
    }
    fn svd_tall_into(
        mat: &[Self],
        m: usize,
        n: usize,
        ws: &mut SvdWorkspace<Self>,
        u: &mut Vec<Self>,
        s: &mut Vec<f64>,
        vh: &mut Vec<Self>,
    ) {
        svd_complex_tall_into(mat, m, n, ws, u, s, vh);
    }
    fn lq_thin(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<Self>) {
        lq_complex_thin(mat, m, n)
    }
    fn qr_thin(mat: &[Self], m: usize, n: usize) -> (Vec<Self>, Vec<Self>) {
        qr_complex_thin(mat, m, n)
    }
    fn slice_norm(v: &[Self]) -> f64 {
        crate::util::scaled_norm_c64(v)
    }
}

/// MPS genérico con conservación explícita de carga U(1) por bloques en cada enlace (2·S^z ∈ ℤ):
/// cada estado de enlace `a` lleva su carga exacta `q_bonds[site][a]`, y el SVD de dos sitios
/// factoriza bloque por bloque dentro de cada sector de carga `q_mid`.
#[derive(Clone)]
pub struct U1MpsGen<T> {
    pub l: usize,
    pub q_bonds: Vec<Vec<i32>>, // l + 1 vectores de cargas de enlace (2·S^z acumulado)
    pub tensors: Vec<Vec<T>>,   // [s * dl * dr + a * dr + b]
    pub center_s: Vec<f64>,     // valores singulares en el último corte central
    pub bond_s: Vec<Vec<f64>>,  // valores singulares por enlace (índice 1..l)
}

pub type U1Mps = U1MpsGen<f64>;
pub type U1Cmps = U1MpsGen<C>;

pub(super) const PHYS_Q: [i32; 2] = [1, -1];

/// Metadatos de un sector U(1) dentro de los pools contiguos de `U1HeffScratch`.
#[derive(Clone, Copy)]
struct SectorSvdMeta {
    q_mid: i32,
    l0: usize,
    l1: usize,
    r0: usize,
    r1: usize,
    u_off: usize,
    s_off: usize,
    s_len: usize,
    vh_off: usize,
}

#[derive(Clone, Copy)]
struct SvdPick {
    sig: f64,
    q: i32,
    sec_idx: usize,
    col_idx: usize,
}

/// Workspace reutilizable para contracciones factorizadas O(D·χ³) de H_eff, entornos MPO y SVD por
/// bloques U(1) (`u1_svd_split_two_site`) sin asignaciones temporales por enlace ni por sector (P2-10).
/// Invariante: `lt`, `t_l` y `t_r` se limpian únicamente en sus índices activos al finalizar
/// `u1_apply_two_site_heff`, manteniéndose en cero en todos los sectores de carga prohibidos.
pub(super) struct U1HeffScratch<T> {
    pub(super) theta_full: Vec<T>,
    lt: Vec<T>,
    t_l: Vec<T>,
    t_r: Vec<T>,
    env_a: Vec<T>,
    env_b: Vec<T>,
    used_l: Vec<bool>,
    used_r: Vec<bool>,
    svd_left: Vec<(i32, usize, usize)>,
    svd_right: Vec<(i32, usize, usize)>,
    svd_mat: Vec<T>,
    svd_u_blk: Vec<T>,
    svd_s_blk: Vec<f64>,
    svd_vh_blk: Vec<T>,
    svd_u_pool: Vec<T>,
    svd_s_pool: Vec<f64>,
    svd_vh_pool: Vec<T>,
    svd_sectors: Vec<SectorSvdMeta>,
    svd_picks: Vec<SvdPick>,
    svd_ws: SvdWorkspace<T>,
}

impl<T: MpsScalar> U1HeffScratch<T> {
    pub(super) fn new() -> Self {
        Self {
            theta_full: Vec::new(),
            lt: Vec::new(),
            t_l: Vec::new(),
            t_r: Vec::new(),
            env_a: Vec::new(),
            env_b: Vec::new(),
            used_l: Vec::new(),
            used_r: Vec::new(),
            svd_left: Vec::new(),
            svd_right: Vec::new(),
            svd_mat: Vec::new(),
            svd_u_blk: Vec::new(),
            svd_s_blk: Vec::new(),
            svd_vh_blk: Vec::new(),
            svd_u_pool: Vec::new(),
            svd_s_pool: Vec::new(),
            svd_vh_pool: Vec::new(),
            svd_sectors: Vec::new(),
            svd_picks: Vec::new(),
            svd_ws: SvdWorkspace::new(),
        }
    }
}

/// Reutiliza un vector de cubos `Vec<Vec<X>>` limpiando el prefijo `..len` sin liberar capacidades.
#[inline]
pub(super) fn reset_buckets<X>(v: &mut Vec<Vec<X>>, len: usize) {
    if v.len() < len {
        v.resize_with(len, Vec::new);
    }
    for bucket in v.iter_mut().take(len) {
        bucket.clear();
    }
}

/// Contexto reutilizable precalculado por sectores de carga U(1) de un enlace `(i, i+1)` para
/// `u1_apply_two_site_heff`. Mantiene búferes planos entre enlaces/barridos sin `BTreeMap` por enlace.
pub(super) struct U1TwoSiteCtx<T> {
    dl: usize,
    dr: usize,
    wl_dl: usize,
    w_mid: usize,
    wr_dr: usize,
    pub(super) valid: Vec<(usize, usize, usize, usize, usize)>,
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
    pub(super) fn new() -> Self {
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

    pub(super) fn prepare(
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
        if dl == 0 || dr == 0 || wl_dl == 0 || wr_dr == 0 {
            return 0;
        }
        let Some(le_need) = dl.checked_mul(wl_dl).and_then(|v| v.checked_mul(dl)) else {
            return 0;
        };
        let Some(re_need) = dr.checked_mul(wr_dr).and_then(|v| v.checked_mul(dr)) else {
            return 0;
        };
        if le.len() < le_need || re.len() < re_need {
            return 0;
        }
        for (s1, &q1) in PHYS_Q.iter().enumerate() {
            for (s2, &q2) in PHYS_Q.iter().enumerate() {
                let dq = q1 + q2;
                for (a, &qla) in ql.iter().enumerate() {
                    let Some(qa) = qla.checked_add(dq) else {
                        continue;
                    };
                    for (b, &qrb) in qr.iter().enumerate() {
                        if qa == qrb {
                            let idx = ((s1 * 2 + s2) * dl + a) * dr + b;
                            self.valid.push((s1, s2, a, b, idx));
                        }
                    }
                }
            }
        }
        if self.valid.is_empty() {
            return 0;
        }

        // Comprobar rango de cargas U(1) con aritmética segura antes de construir tablas indexadas
        const MAX_Q_SPAN: usize = 65_536;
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
        let Some(ql_diff) = ql_max.checked_sub(ql_min) else {
            self.valid.clear();
            return 0;
        };
        let Some(qr_diff) = qr_max.checked_sub(qr_min) else {
            self.valid.clear();
            return 0;
        };
        let Some(dq_min) = qr_min.checked_sub(ql_max) else {
            self.valid.clear();
            return 0;
        };
        let Some(dq_max) = qr_max.checked_sub(ql_min) else {
            self.valid.clear();
            return 0;
        };
        let Some(dq_diff) = dq_max.checked_sub(dq_min) else {
            self.valid.clear();
            return 0;
        };
        let ql_span = ql_diff as usize + 1;
        let qr_span = qr_diff as usize + 1;
        let dq_span = dq_diff as usize + 1;
        if ql_span > MAX_Q_SPAN || qr_span > MAX_Q_SPAN || dq_span > MAX_Q_SPAN {
            self.valid.clear();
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
                        if let Some(dq) = ql[bl].checked_sub(q_al) {
                            if !dqs.contains(&dq) {
                                dqs.push(dq);
                            }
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
                        if let Some(dq) = dql.checked_add(phys_dq) {
                            if !slot.contains(&dq) {
                                slot.push(dq);
                            }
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
                            let Some(q_r) = ql_min.checked_add(q_off as i32).and_then(|v| v.checked_add(dq)) else {
                                continue;
                            };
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

/// Contrae dos tensores vecinos `ta` y `tb` en el subespacio válido U(1) reutilizando `out`.
pub(super) fn u1_contract_two_site_into<T: MpsScalar>(
    ta: &[T],
    tb: &[T],
    dl: usize,
    dm: usize,
    dr: usize,
    valid: &[(usize, usize, usize, usize, usize)],
    out: &mut Vec<T>,
) {
    out.clear();
    out.reserve(valid.len());
    for &(s1, s2, a, b, _) in valid {
        let mut sum = T::zero();
        for m in 0..dm {
            sum += ta[s1 * dl * dm + a * dm + m] * tb[s2 * dm * dr + m * dr + b];
        }
        out.push(sum);
    }
}

/// Contracción factorizada en 3 pasos del entorno izquierdo MPO in-place sobre `out`:
/// `L·A → W·(L·A) → A†·W·L·A` (reutiliza capacidad entre enlaces y barridos).
pub(super) fn u1_update_left_into<T: MpsScalar>(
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
pub(super) fn u1_update_right_into<T: MpsScalar>(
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
pub(super) fn u1_apply_two_site_heff<T: MpsScalar>(
    ctx: &U1TwoSiteCtx<T>,
    x_sub: &[T],
    y_sub: &mut [T],
    sc: &mut U1HeffScratch<T>,
) {
    let (dl, dr) = (ctx.dl, ctx.dr);
    let Some(stride) = dl.checked_mul(dr) else {
        y_sub.fill(T::nan());
        return;
    };
    let Some(lt_len) = ctx.wl_dl.checked_mul(4).and_then(|v| v.checked_mul(stride)) else {
        y_sub.fill(T::nan());
        return;
    };
    let Some(tl_len) = ctx.w_mid.checked_mul(4).and_then(|v| v.checked_mul(stride)) else {
        y_sub.fill(T::nan());
        return;
    };
    let Some(tr_len) = ctx.wr_dr.checked_mul(4).and_then(|v| v.checked_mul(stride)) else {
        y_sub.fill(T::nan());
        return;
    };
    if !crate::util::try_resize_vec(&mut sc.lt, lt_len, T::zero())
        || !crate::util::try_resize_vec(&mut sc.t_l, tl_len, T::zero())
        || !crate::util::try_resize_vec(&mut sc.t_r, tr_len, T::zero())
    {
        y_sub.fill(T::nan());
        return;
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

/// SVD por bloques de carga `q_mid = q_L[a] + q(s1) = q_R[b] − q(s2)` de un tensor de dos sitios,
/// reutilizando todos los búferes temporales y el `SvdWorkspace` dentro de `sc` (P2-10).
/// Devuelve `(new_q, new_a, new_b, s_vec)`.
#[allow(clippy::type_complexity)]
pub(super) fn u1_svd_split_two_site<T: MpsScalar>(
    ql: &[i32],
    qr: &[i32],
    valid: &[(usize, usize, usize, usize, usize)],
    psi_sub: &[T],
    chi_max: usize,
    going_right: bool,
    sc: &mut U1HeffScratch<T>,
) -> Option<(Vec<i32>, Vec<T>, Vec<T>, Vec<f64>)> {
    if psi_sub.len() < valid.len() || psi_sub[..valid.len()].iter().any(|z| !z.is_finite()) {
        return None;
    }
    let dl = ql.len();
    let dr = qr.len();
    sc.svd_left.clear();
    sc.svd_left.reserve(2 * dl);
    for (s1, &q1) in PHYS_Q.iter().enumerate() {
        for (a, &qla) in ql.iter().enumerate() {
            let q = qla.checked_add(q1)?;
            sc.svd_left.push((q, s1, a));
        }
    }
    sc.svd_left.sort_by_key(|&(q, _, _)| q);

    sc.svd_right.clear();
    sc.svd_right.reserve(2 * dr);
    for (s2, &q2) in PHYS_Q.iter().enumerate() {
        for (b, &qrb) in qr.iter().enumerate() {
            let q = qrb.checked_sub(q2)?;
            sc.svd_right.push((q, s2, b));
        }
    }
    sc.svd_right.sort_by_key(|&(q, _, _)| q);

    sc.theta_full.resize(4 * dl * dr, T::zero());
    sc.theta_full[..4 * dl * dr].fill(T::zero());
    for (k, &(_, _, _, _, idx)) in valid.iter().enumerate() {
        sc.theta_full[idx] = psi_sub[k];
    }

    sc.svd_sectors.clear();
    sc.svd_u_pool.clear();
    sc.svd_s_pool.clear();
    sc.svd_vh_pool.clear();
    let mut s_max_global = 0.0f64;
    let mut li = 0usize;
    let mut ri = 0usize;
    while li < sc.svd_left.len() && ri < sc.svd_right.len() {
        let ql_cur = sc.svd_left[li].0;
        let qr_cur = sc.svd_right[ri].0;
        if ql_cur < qr_cur {
            while li < sc.svd_left.len() && sc.svd_left[li].0 == ql_cur {
                li += 1;
            }
            continue;
        }
        if qr_cur < ql_cur {
            while ri < sc.svd_right.len() && sc.svd_right[ri].0 == qr_cur {
                ri += 1;
            }
            continue;
        }
        let l0 = li;
        while li < sc.svd_left.len() && sc.svd_left[li].0 == ql_cur {
            li += 1;
        }
        let r0 = ri;
        while ri < sc.svd_right.len() && sc.svd_right[ri].0 == qr_cur {
            ri += 1;
        }
        let bm = li - l0;
        let bn = ri - r0;
        sc.svd_mat.clear();
        sc.svd_mat.resize(bm * bn, T::zero());
        for (ii, &(_, s1, a)) in sc.svd_left[l0..li].iter().enumerate() {
            for (jj, &(_, s2, b)) in sc.svd_right[r0..ri].iter().enumerate() {
                sc.svd_mat[ii * bn + jj] = sc.theta_full[((s1 * 2 + s2) * dl + a) * dr + b];
            }
        }
        T::svd_tall_into(
            &sc.svd_mat,
            bm,
            bn,
            &mut sc.svd_ws,
            &mut sc.svd_u_blk,
            &mut sc.svd_s_blk,
            &mut sc.svd_vh_blk,
        );
        if !sc.svd_s_blk.iter().all(|v| v.is_finite())
            || !sc.svd_u_blk.iter().all(|z| z.is_finite())
            || !sc.svd_vh_blk.iter().all(|z| z.is_finite())
        {
            return None;
        }
        if let Some(&s0) = sc.svd_s_blk.first() {
            if s0 > s_max_global {
                s_max_global = s0;
            }
        }
        let u_off = sc.svd_u_pool.len();
        let s_off = sc.svd_s_pool.len();
        let s_len = sc.svd_s_blk.len();
        let vh_off = sc.svd_vh_pool.len();
        sc.svd_u_pool.extend_from_slice(&sc.svd_u_blk);
        sc.svd_s_pool.extend_from_slice(&sc.svd_s_blk);
        sc.svd_vh_pool.extend_from_slice(&sc.svd_vh_blk);
        sc.svd_sectors.push(SectorSvdMeta {
            q_mid: ql_cur,
            l0,
            l1: li,
            r0,
            r1: ri,
            u_off,
            s_off,
            s_len,
            vh_off,
        });
    }

    // Truncado relativo al máximo global `s_max_global` en todos los sectores U(1) sin clonar columnas.
    let tol_abs = if s_max_global > 0.0 { 1e-13 * s_max_global } else { f64::INFINITY };
    sc.svd_picks.clear();
    let mut fallback: Option<SvdPick> = None;
    for (sec_idx, sec) in sc.svd_sectors.iter().enumerate() {
        for (col_idx, &sig) in sc.svd_s_pool[sec.s_off..sec.s_off + sec.s_len].iter().enumerate() {
            if sig < tol_abs {
                if col_idx == 0 && fallback.is_none_or(|fb| sig > fb.sig) {
                    fallback = Some(SvdPick { sig, q: sec.q_mid, sec_idx, col_idx: 0 });
                }
                continue;
            }
            sc.svd_picks.push(SvdPick { sig, q: sec.q_mid, sec_idx, col_idx });
        }
    }
    if sc.svd_picks.is_empty() {
        let fb = fallback?;
        sc.svd_picks.push(fb);
    }
    sc.svd_picks.sort_by(|a, b| b.sig.total_cmp(&a.sig));
    if sc.svd_picks.len() > chi_max {
        sc.svd_picks.truncate(chi_max);
    }
    let k_new = sc.svd_picks.len();
    let s_top = sc.svd_picks.first().map_or(0.0, |e| e.sig);
    let s_norm = if s_top > 0.0 && s_top.is_finite() {
        s_top * sc.svd_picks.iter().map(|e| (e.sig / s_top).powi(2)).sum::<f64>().sqrt()
    } else {
        0.0
    };
    if !(s_norm > 0.0 && s_norm.is_finite()) {
        return None;
    }
    let s_vec: Vec<f64> = sc.svd_picks.iter().map(|e| e.sig / s_norm).collect();
    let mut new_q = Vec::with_capacity(k_new);
    let mut new_a = vec![T::zero(); 2 * dl * k_new];
    let mut new_b = vec![T::zero(); 2 * k_new * dr];
    for (c, e) in sc.svd_picks.iter().enumerate() {
        new_q.push(e.q);
        let sn = e.sig / s_norm;
        let sec = sc.svd_sectors[e.sec_idx];
        let kk = sec.s_len;
        let bn = sec.r1 - sec.r0;
        let col = e.col_idx;
        let u_slice = &sc.svd_u_pool[sec.u_off..];
        let vh_slice = &sc.svd_vh_pool[sec.vh_off..];
        for (ii, &(_, s1, a)) in sc.svd_left[sec.l0..sec.l1].iter().enumerate() {
            let uval = u_slice[ii * kk + col];
            new_a[s1 * dl * k_new + a * k_new + c] = if going_right { uval } else { uval.scale_real(sn) };
        }
        for (jj, &(_, s2, b)) in sc.svd_right[sec.r0..sec.r1].iter().enumerate() {
            let vval = vh_slice[col * bn + jj];
            new_b[s2 * k_new * dr + c * dr + b] = if going_right { vval.scale_real(sn) } else { vval };
        }
    }
    Some((new_q, new_a, new_b, s_vec))
}

/// Norma Euclídea escalada de un slice `MpsScalar`, delegada a `crate::util::scaled_norm_{f64,c64}`.
#[inline]
fn slice_norm_scaled<T: MpsScalar>(v: &[T]) -> f64 {
    T::slice_norm(v)
}

/// Recorre en dos punteros los sectores U(1) coincidentes entre dos slices ordenados por carga `q`.
/// Devuelve `false` de inmediato si el callback `on_sector` aborta por error numérico.
fn for_each_matching_u1_sector<'a, L, R, F>(
    left: &'a [L],
    right: &'a [R],
    key_l: impl Fn(&L) -> i32,
    key_r: impl Fn(&R) -> i32,
    mut on_sector: F,
) -> bool
where
    F: FnMut(i32, &'a [L], &'a [R]) -> bool,
{
    let (mut li, mut ri) = (0usize, 0usize);
    while li < left.len() && ri < right.len() {
        let ql = key_l(&left[li]);
        let qr = key_r(&right[ri]);
        if ql < qr {
            while li < left.len() && key_l(&left[li]) == ql {
                li += 1;
            }
            continue;
        }
        if qr < ql {
            while ri < right.len() && key_r(&right[ri]) == qr {
                ri += 1;
            }
            continue;
        }
        let l0 = li;
        while li < left.len() && key_l(&left[li]) == ql {
            li += 1;
        }
        let r0 = ri;
        while ri < right.len() && key_r(&right[ri]) == qr {
            ri += 1;
        }
        if !on_sector(ql, &left[l0..li], &right[r0..ri]) {
            return false;
        }
    }
    true
}

impl<T: MpsScalar> U1MpsGen<T> {
    /// Ortogonaliza a la derecha el enlace `i` (absorbiendo `L` o `U·S` en `i-1`).
    /// - Si `record_bond == false` (p. ej. `seed_u1`), usa factorización LQ delgada de Householder
    ///   por bloque U(1) (10–20× más rápida que SVD de Jacobi).
    /// - Si `record_bond == true`, usa SVD por bloque sin clonar columnas y actualiza `bond_s[i]` y
    ///   `center_s` con el espectro de Schmidt normalizado del corte `i`.
    /// - Si `renorm_left == true`, renormaliza `tensors[i-1]` y devuelve `false` si colapsa a cero.
    fn right_canonicalize_bond(&mut self, i: usize, renorm_left: bool, record_bond: bool) -> bool {
        if i == 0 || i >= self.l || self.q_bonds.len() <= i + 1 || self.tensors.len() <= i {
            return false;
        }
        let dl = self.q_bonds[i].len();
        let dr = self.q_bonds[i + 1].len();
        let dl_prev = self.q_bonds[i - 1].len();
        if dl == 0
            || dr == 0
            || dl_prev == 0
            || self.tensors[i].len() < 2 * dl * dr
            || self.tensors[i - 1].len() < 2 * dl_prev * dl
            || self.tensors[i].iter().any(|z| !z.is_finite())
        {
            return false;
        }
        let mut left_entries: Vec<(i32, usize)> = Vec::with_capacity(dl);
        for (a, &qa) in self.q_bonds[i].iter().enumerate() {
            left_entries.push((qa, a));
        }
        left_entries.sort_by_key(|&(q, _)| q);

        let mut right_entries: Vec<(i32, usize, usize)> = Vec::with_capacity(2 * dr);
        for (s, &pq) in PHYS_Q.iter().enumerate() {
            for (b, &qb) in self.q_bonds[i + 1].iter().enumerate() {
                let Some(q) = qb.checked_sub(pq) else {
                    return false;
                };
                right_entries.push((q, s, b));
            }
        }
        right_entries.sort_by_key(|&(q, _, _)| q);

        let mut mat: Vec<T> = Vec::new();

        if !record_bond {
            struct BondSectorLq<'a, T> {
                q: i32,
                l_idx: &'a [(i32, usize)],
                r_idx: &'a [(i32, usize, usize)],
                l_mat: Vec<T>,
                q_mat: Vec<T>,
                k: usize,
            }
            let mut sector_lqs: Vec<BondSectorLq<'_, T>> = Vec::new();
            let ok_lq = for_each_matching_u1_sector(
                &left_entries,
                &right_entries,
                |e| e.0,
                |e| e.0,
                |ql_cur, l_idx, r_idx| {
                    let bm = l_idx.len();
                    let bn = r_idx.len();
                    mat.clear();
                    mat.resize(bm * bn, T::zero());
                    let mut has_nonzero = false;
                    for (ii, &(_, a)) in l_idx.iter().enumerate() {
                        for (jj, &(_, s, b)) in r_idx.iter().enumerate() {
                            let v = self.tensors[i][s * dl * dr + a * dr + b];
                            if !v.is_zero() {
                                has_nonzero = true;
                            }
                            mat[ii * bn + jj] = v;
                        }
                    }
                    if !has_nonzero {
                        return true;
                    }
                    let (l_mat, q_mat) = T::lq_thin(&mat, bm, bn);
                    let k = bm.min(bn);
                    if l_mat.len() != bm * k
                        || q_mat.len() != k * bn
                        || !l_mat.iter().all(|z| z.is_finite())
                        || !q_mat.iter().all(|z| z.is_finite())
                    {
                        return false;
                    }
                    sector_lqs.push(BondSectorLq { q: ql_cur, l_idx, r_idx, l_mat, q_mat, k });
                    true
                },
            );
            if !ok_lq {
                return false;
            }
            if sector_lqs.is_empty() {
                if renorm_left {
                    return false;
                }
                let Some(q_iso) = self.q_bonds[i + 1].first().copied().unwrap_or(0).checked_sub(PHYS_Q[0]) else {
                    return false;
                };
                let mut new_right = vec![T::zero(); 2 * dr];
                if !new_right.is_empty() {
                    new_right[0] = T::one();
                }
                self.q_bonds[i] = vec![q_iso];
                self.tensors[i] = new_right;
                self.tensors[i - 1] = vec![T::zero(); 2 * dl_prev];
                return true;
            }
            let kn: usize = sector_lqs.iter().map(|s| s.k).sum();
            let mut new_q = Vec::with_capacity(kn);
            let mut new_right = vec![T::zero(); 2 * kn * dr];
            let mut new_left = vec![T::zero(); 2 * dl_prev * kn];
            let mut col_off = 0usize;
            for sec in &sector_lqs {
                let bn = sec.r_idx.len();
                let k = sec.k;
                for c in 0..k {
                    new_q.push(sec.q);
                    let gcol = col_off + c;
                    for (jj, &(_, s, b)) in sec.r_idx.iter().enumerate() {
                        new_right[s * kn * dr + gcol * dr + b] = sec.q_mat[c * bn + jj];
                    }
                    for s in 0..2 {
                        for ap in 0..dl_prev {
                            let mut sum = T::zero();
                            let base = s * dl_prev * dl + ap * dl;
                            for (ii, &(_, a)) in sec.l_idx.iter().enumerate().skip(c) {
                                let lv = sec.l_mat[ii * k + c];
                                if !lv.is_zero() {
                                    sum += self.tensors[i - 1][base + a] * lv;
                                }
                            }
                            new_left[s * dl_prev * kn + ap * kn + gcol] = sum;
                        }
                    }
                }
                col_off += k;
            }
            if renorm_left {
                let lnrm = slice_norm_scaled(&new_left);
                if !lnrm.is_finite() || lnrm < 1e-15 {
                    return false;
                }
                for x in &mut new_left {
                    *x = x.div_real(lnrm);
                }
            }
            self.q_bonds[i] = new_q;
            self.tensors[i] = new_right;
            self.tensors[i - 1] = new_left;
            return true;
        }

        struct BondSectorSvd<'a, T> {
            q: i32,
            l_idx: &'a [(i32, usize)],
            r_idx: &'a [(i32, usize, usize)],
            u: Vec<T>,
            svals: Vec<f64>,
            vh: Vec<T>,
        }
        let mut sector_svds: Vec<BondSectorSvd<'_, T>> = Vec::new();
        let mut s_max_global = 0.0f64;
        let mut svd_ws = SvdWorkspace::new();
        let ok_svd = for_each_matching_u1_sector(
            &left_entries,
            &right_entries,
            |e| e.0,
            |e| e.0,
            |ql_cur, l_idx, r_idx| {
                let bm = l_idx.len();
                let bn = r_idx.len();
                mat.clear();
                mat.resize(bm * bn, T::zero());
                for (ii, &(_, a)) in l_idx.iter().enumerate() {
                    for (jj, &(_, s, b)) in r_idx.iter().enumerate() {
                        mat[ii * bn + jj] = self.tensors[i][s * dl * dr + a * dr + b];
                    }
                }
                let (mut u, mut svals, mut vh) = (Vec::new(), Vec::new(), Vec::new());
                T::svd_tall_into(&mat, bm, bn, &mut svd_ws, &mut u, &mut svals, &mut vh);
                if !svals.iter().all(|v| v.is_finite())
                    || !u.iter().all(|z| z.is_finite())
                    || !vh.iter().all(|z| z.is_finite())
                {
                    return false;
                }
                if let Some(&s0) = svals.first() {
                    if s0 > s_max_global {
                        s_max_global = s0;
                    }
                }
                sector_svds.push(BondSectorSvd { q: ql_cur, l_idx, r_idx, u, svals, vh });
                true
            },
        );
        if !ok_svd {
            return false;
        }
        // Umbral relativo global `1e-13 * s_max_global`; nunca inyecta norma 1.0 en bloques nulos.
        let tol_abs = if s_max_global > 0.0 { 1e-13 * s_max_global } else { f64::INFINITY };
        let mut new_q = Vec::new();
        let mut kept_s: Vec<f64> = Vec::new();
        let mut picks: Vec<(usize, usize, f64)> = Vec::new();
        let mut fallback: Option<(f64, i32, usize)> = None;
        for (sec_idx, sec) in sector_svds.iter().enumerate() {
            for (c, &sc) in sec.svals.iter().enumerate() {
                if !sc.is_finite() || sc < tol_abs {
                    if c == 0 && sc.is_finite() && fallback.is_none_or(|fb| sc > fb.0) {
                        fallback = Some((sc, sec.q, sec_idx));
                    }
                    continue;
                }
                new_q.push(sec.q);
                kept_s.push(sc);
                picks.push((sec_idx, c, sc));
            }
        }
        let mut trivial_empty = false;
        if new_q.is_empty() {
            if renorm_left && s_max_global <= 0.0 {
                return false;
            }
            if let Some((sc, q, sec_idx)) = fallback {
                new_q.push(q);
                kept_s.push(sc);
                picks.push((sec_idx, 0, sc));
            } else if renorm_left {
                return false;
            } else {
                let Some(q_iso) = self.q_bonds[i + 1].first().copied().unwrap_or(0).checked_sub(PHYS_Q[0]) else {
                    return false;
                };
                new_q.push(q_iso);
                kept_s.push(0.0);
                trivial_empty = true;
            }
        }
        let kn = new_q.len();
        let mut new_right = vec![T::zero(); 2 * kn * dr];
        let mut new_left = vec![T::zero(); 2 * dl_prev * kn];
        if trivial_empty {
            if !new_right.is_empty() {
                new_right[0] = T::one();
            }
        } else {
            for (c, &(sec_idx, col, sc)) in picks.iter().enumerate() {
                let sec = &sector_svds[sec_idx];
                let bn = sec.r_idx.len();
                let kk = sec.svals.len();
                for (jj, &(_, s, b)) in sec.r_idx.iter().enumerate() {
                    new_right[s * kn * dr + c * dr + b] = sec.vh[col * bn + jj];
                }
                for s in 0..2 {
                    for ap in 0..dl_prev {
                        let mut sum = T::zero();
                        let base = s * dl_prev * dl + ap * dl;
                        for (ii, &(_, a)) in sec.l_idx.iter().enumerate() {
                            sum += self.tensors[i - 1][base + a] * sec.u[ii * kk + col].scale_real(sc);
                        }
                        new_left[s * dl_prev * kn + ap * kn + c] = sum;
                    }
                }
            }
        }
        if renorm_left {
            let lnrm = slice_norm_scaled(&new_left);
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
            s_top * kept_s.iter().map(|&v| (v / s_top).powi(2)).sum::<f64>().sqrt()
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

    /// Ortogonaliza a la izquierda el enlace `i + 1` (factorización QR delgada de Householder por
    /// bloque U(1), absorbiendo `R` en `tensors[i + 1]` y dejando `tensors[i]` isométrico a la izquierda).
    fn left_canonicalize_bond(&mut self, i: usize) -> bool {
        if i + 1 >= self.l || self.q_bonds.len() <= i + 2 || self.tensors.len() <= i + 1 {
            return false;
        }
        let dl = self.q_bonds[i].len();
        let dr = self.q_bonds[i + 1].len();
        let dr_next = self.q_bonds[i + 2].len();
        if dl == 0
            || dr == 0
            || dr_next == 0
            || self.tensors[i].len() < 2 * dl * dr
            || self.tensors[i + 1].len() < 2 * dr * dr_next
            || self.tensors[i].iter().any(|z| !z.is_finite())
        {
            return false;
        }

        let mut left_entries: Vec<(i32, usize, usize)> = Vec::with_capacity(2 * dl);
        for (s, &pq) in PHYS_Q.iter().enumerate() {
            for (a, &qa) in self.q_bonds[i].iter().enumerate() {
                let Some(q) = qa.checked_add(pq) else {
                    return false;
                };
                left_entries.push((q, s, a));
            }
        }
        left_entries.sort_by_key(|&(q, _, _)| q);

        let mut right_entries: Vec<(i32, usize)> = Vec::with_capacity(dr);
        for (b, &qb) in self.q_bonds[i + 1].iter().enumerate() {
            right_entries.push((qb, b));
        }
        right_entries.sort_by_key(|&(q, _)| q);

        struct BondSectorQr<'a, T> {
            q: i32,
            l_idx: &'a [(i32, usize, usize)],
            r_idx: &'a [(i32, usize)],
            q_mat: Vec<T>,
            r_mat: Vec<T>,
            k: usize,
        }
        let mut mat: Vec<T> = Vec::new();
        let mut sector_qrs: Vec<BondSectorQr<'_, T>> = Vec::new();
        let ok_qr = for_each_matching_u1_sector(
            &left_entries,
            &right_entries,
            |e| e.0,
            |e| e.0,
            |ql_cur, l_idx, r_idx| {
                let bm = l_idx.len();
                let bn = r_idx.len();
                mat.clear();
                mat.resize(bm * bn, T::zero());
                let mut has_nonzero = false;
                for (ii, &(_, s, a)) in l_idx.iter().enumerate() {
                    for (jj, &(_, b)) in r_idx.iter().enumerate() {
                        let v = self.tensors[i][s * dl * dr + a * dr + b];
                        if !v.is_zero() {
                            has_nonzero = true;
                        }
                        mat[ii * bn + jj] = v;
                    }
                }
                if !has_nonzero {
                    return true;
                }
                let (q_mat, r_mat) = T::qr_thin(&mat, bm, bn);
                let k = bm.min(bn);
                if q_mat.len() != bm * k
                    || r_mat.len() != k * bn
                    || !q_mat.iter().all(|z| z.is_finite())
                    || !r_mat.iter().all(|z| z.is_finite())
                {
                    return false;
                }
                sector_qrs.push(BondSectorQr { q: ql_cur, l_idx, r_idx, q_mat, r_mat, k });
                true
            },
        );
        if !ok_qr {
            return false;
        }

        if sector_qrs.is_empty() {
            let Some(q_iso) = self.q_bonds[i].first().copied().unwrap_or(0).checked_add(PHYS_Q[0]) else {
                return false;
            };
            let mut new_left = vec![T::zero(); 2 * dl];
            if !new_left.is_empty() {
                new_left[0] = T::one();
            }
            self.q_bonds[i + 1] = vec![q_iso];
            self.tensors[i] = new_left;
            self.tensors[i + 1] = vec![T::zero(); 2 * dr_next];
            return true;
        }

        let kn: usize = sector_qrs.iter().map(|s| s.k).sum();
        let mut new_q = Vec::with_capacity(kn);
        let mut new_left = vec![T::zero(); 2 * dl * kn];
        let mut new_right = vec![T::zero(); 2 * kn * dr_next];
        let mut col_off = 0usize;
        for sec in &sector_qrs {
            let bn = sec.r_idx.len();
            let k = sec.k;
            for c in 0..k {
                new_q.push(sec.q);
                let gcol = col_off + c;
                for (ii, &(_, s, a)) in sec.l_idx.iter().enumerate() {
                    new_left[s * dl * kn + a * kn + gcol] = sec.q_mat[ii * k + c];
                }
                for s in 0..2 {
                    let src_s = s * dr * dr_next;
                    let dst_row = s * kn * dr_next + gcol * dr_next;
                    for (jj, &(_, b)) in sec.r_idx.iter().enumerate().skip(c) {
                        let rv = sec.r_mat[c * bn + jj];
                        if !rv.is_zero() {
                            let src_row = src_s + b * dr_next;
                            for bp in 0..dr_next {
                                new_right[dst_row + bp] += rv * self.tensors[i + 1][src_row + bp];
                            }
                        }
                    }
                }
            }
            col_off += k;
        }
        self.q_bonds[i + 1] = new_q;
        self.tensors[i] = new_left;
        self.tensors[i + 1] = new_right;
        true
    }

    /// Verifica los invariantes de forma (`q_bonds` y `tensors`) antes de contraer el MPS.
    pub fn validate_shapes(&self) -> bool {
        if self.l == 0
            || self.tensors.len() != self.l
            || self.q_bonds.len() != self.l + 1
            || self.q_bonds[0].len() != 1
            || self.q_bonds[self.l].len() != 1
        {
            return false;
        }
        for i in 0..self.l {
            let dl = self.q_bonds[i].len();
            let dr = self.q_bonds[i + 1].len();
            let Some(expected) = 2usize.checked_mul(dl).and_then(|v| v.checked_mul(dr)) else {
                return false;
            };
            if dl == 0 || dr == 0 || self.tensors[i].len() != expected {
                return false;
            }
        }
        true
    }

    /// Marca tensores y espectros de Schmidt (`bond_s`, `center_s`) con `NaN` tras un aborto
    /// de canonización o DMRG para impedir que lectores `right_canonical` lean datos obsoletos (P1-2).
    pub(crate) fn poison_nan(&mut self) {
        for t in &mut self.tensors {
            t.fill(T::nan());
        }
        for bs in &mut self.bond_s {
            bs.truncate(1);
            bs.resize(1, f64::NAN);
            bs.fill(f64::NAN);
        }
        self.center_s.truncate(1);
        self.center_s.resize(1, f64::NAN);
        self.center_s.fill(f64::NAN);
    }

    /// Canoniza mediante barrido completo izquierda→derecha (QR U(1)) seguido de derecha→izquierda
    /// (SVD U(1)), dejando el estado en forma canónica derecha normalizada con centro en el sitio 0,
    /// refrescando exactamente todos los espectros de Schmidt (`bond_s` y `center_s`), y devolviendo
    /// la norma original (en escala logarítmica para evitar overflow/underflow en cadenas largas).
    pub fn canonicalize_and_normalize(&mut self) -> f64 {
        if self.l == 0 {
            return 0.0;
        }
        if !self.validate_shapes() {
            self.poison_nan();
            return f64::NAN;
        }
        if self.tensors.iter().any(|t| t.iter().any(|z| !z.is_finite())) {
            self.poison_nan();
            return f64::NAN;
        }
        let clear_zero = |mps: &mut Self| {
            if let Some(t0) = mps.tensors.first_mut() {
                t0.fill(T::zero());
            }
            for bs in &mut mps.bond_s {
                bs.clear();
            }
            mps.center_s.clear();
        };

        // Pre-normalización por sitio: evita overflow/underflow tanto en tensores subnormales
        // (1e-315) como en cadenas largas escaladas ((1e40)^L) antes de QR y SVD.
        let mut log_norm = 0.0f64;
        for t in &mut self.tensors {
            let s = slice_norm_scaled(t);
            if !s.is_finite() {
                self.poison_nan();
                return f64::NAN;
            }
            if s == 0.0 {
                clear_zero(self);
                return 0.0;
            }
            for z in t.iter_mut() {
                *z = z.div_real(s);
            }
            log_norm += s.ln();
        }

        // 1. Barrido izquierda -> derecha (QR delgada por sector U(1)): deja `0..l-1` isométricos a la izquierda.
        for i in 0..self.l.saturating_sub(1) {
            if !self.left_canonicalize_bond(i) {
                self.poison_nan();
                return f64::NAN;
            }
            let step_nrm = slice_norm_scaled(&self.tensors[i + 1]);
            if !step_nrm.is_finite() {
                self.poison_nan();
                return f64::NAN;
            }
            if step_nrm == 0.0 {
                clear_zero(self);
                return 0.0;
            }
            for z in &mut self.tensors[i + 1] {
                *z = z.div_real(step_nrm);
            }
            log_norm += step_nrm.ln();
        }

        // 2. Barrido derecha -> izquierda (SVD por sector U(1)): con `0..i` isométricos a la izquierda,
        //    los valores singulares en cada enlace `i` son exactamente el espectro de Schmidt del corte.
        for i in (1..self.l).rev() {
            if !self.right_canonicalize_bond(i, false, true) {
                self.poison_nan();
                return f64::NAN;
            }
            let step_nrm = slice_norm_scaled(&self.tensors[i - 1]);
            if !step_nrm.is_finite() {
                self.poison_nan();
                return f64::NAN;
            }
            if step_nrm == 0.0 {
                clear_zero(self);
                return 0.0;
            }
            for z in &mut self.tensors[i - 1] {
                *z = z.div_real(step_nrm);
            }
            log_norm += step_nrm.ln();
        }

        let nrm = slice_norm_scaled(&self.tensors[0]);
        if !nrm.is_finite() {
            self.poison_nan();
            return f64::NAN;
        }
        if nrm == 0.0 {
            clear_zero(self);
            return 0.0;
        }
        for z in &mut self.tensors[0] {
            *z = z.div_real(nrm);
        }
        (log_norm + nrm.ln()).exp()
    }

    /// Ortogonaliza a la derecha (forma canónica derecha con centro en el sitio 0), actualiza los
    /// espectros de Schmidt exactos (`bond_s` y `center_s`) y devuelve la norma original.
    pub fn right_canonicalize(&mut self) -> f64 {
        self.canonicalize_and_normalize()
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

    fn step_left_channels_into(
        l_mat: &[T],
        a: &[T],
        dl: usize,
        dr: usize,
        tmp: &mut Vec<T>,
        m0: &mut Vec<T>,
        m1: &mut Vec<T>,
    ) {
        let dr2 = dr * dr;
        let dldr = dl * dr;
        m0.resize(dr2, T::zero());
        m0[..dr2].fill(T::zero());
        m1.resize(dr2, T::zero());
        m1[..dr2].fill(T::zero());
        tmp.resize(dldr, T::zero());
        for (s, m_s) in [&mut m0[..dr2], &mut m1[..dr2]].into_iter().enumerate() {
            tmp[..dldr].fill(T::zero());
            let off = s * dldr;
            for al in 0..dl {
                let t_row = al * dr;
                for bl in 0..dl {
                    let lv = l_mat[al * dl + bl];
                    if lv.is_zero() {
                        continue;
                    }
                    let a_row = off + bl * dr;
                    for br in 0..dr {
                        tmp[t_row + br] += lv * a[a_row + br];
                    }
                }
            }
            for al in 0..dl {
                let a_row = off + al * dr;
                let t_row = &tmp[al * dr..(al + 1) * dr];
                for ar in 0..dr {
                    let av = a[a_row + ar].conj();
                    if av.is_zero() {
                        continue;
                    }
                    let dst_row = &mut m_s[ar * dr..(ar + 1) * dr];
                    for (dst, &tv) in dst_row.iter_mut().zip(t_row) {
                        *dst += av * tv;
                    }
                }
            }
        }
    }

    /// Calcula las ocupaciones locales ⟨n_i⟩ (i = 0..L−1) en forma canónica derecha (`R[i] = I`
    /// para `i >= 1`), evitando reconstruir los entornos derechos `r_id` en O(L · χ³) y reutilizando scratch.
    pub fn local_occupations_right_canonical(&self) -> Vec<f64> {
        let l = self.l;
        if l == 0 {
            return Vec::new();
        }
        if !self.validate_shapes() {
            return vec![f64::NAN; l];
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
                    for al in 0..dl {
                        let a_row = off + al * dr;
                        let t_row = &tmp[al * dr..(al + 1) * dr];
                        for ar in 0..dr {
                            let av = a[a_row + ar].conj();
                            if av.is_zero() {
                                continue;
                            }
                            let dst_row = &mut next_l[ar * dr..(ar + 1) * dr];
                            for (dst, &tv) in dst_row.iter_mut().zip(t_row) {
                                *dst += av * tv;
                            }
                        }
                    }
                }
            }
            let denom = tr[0] + tr[1];
            *occ_slot = if !tr[0].is_finite() || !denom.is_finite() {
                f64::NAN
            } else if denom <= 1e-30 {
                0.0
            } else {
                tr[0] / denom
            };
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
        if !self.validate_shapes() {
            return vec![f64::NAN; l];
        }
        let r_id = self.build_right_id_envs(0);
        let mut l_id = vec![T::one()];
        let mut tmp: Vec<T> = Vec::new();
        let mut m0: Vec<T> = Vec::new();
        let mut m1: Vec<T> = Vec::new();
        let mut next_l: Vec<T> = Vec::new();
        let mut occ = vec![0.0; l];
        for (i, occ_slot) in occ.iter_mut().enumerate() {
            let dl = self.q_bonds[i].len();
            let dr = self.q_bonds[i + 1].len();
            let dr2 = dr * dr;
            Self::step_left_channels_into(&l_id, &self.tensors[i], dl, dr, &mut tmp, &mut m0, &mut m1);
            let rn = &r_id[i + 1];
            let tr0: f64 = m0[..dr2].iter().zip(rn).map(|(&x, &y)| (x * y).real_part()).sum();
            let tr1: f64 = m1[..dr2].iter().zip(rn).map(|(&x, &y)| (x * y).real_part()).sum();
            let denom = tr0 + tr1;
            *occ_slot = if !tr0.is_finite() || !denom.is_finite() {
                f64::NAN
            } else if denom <= 1e-30 {
                0.0
            } else {
                tr0 / denom
            };
            next_l.resize(dr2, T::zero());
            for k in 0..dr2 {
                next_l[k] = m0[k] + m1[k];
            }
            std::mem::swap(&mut l_id, &mut next_l);
        }
        occ
    }

    fn rung_neel_correlator_impl(&self, r0: usize, dist: usize, right_canonical: bool) -> f64 {
        let Some(r1) = r0.checked_add(dist) else {
            return 0.0;
        };
        let Some(end_site) = r1.checked_mul(2).and_then(|v| v.checked_add(1)) else {
            return 0.0;
        };
        if self.l < 2 || end_site >= self.l {
            return 0.0;
        }
        if !self.validate_shapes() {
            return f64::NAN;
        }
        let r_stop = 2 * r0 + 2;
        let r_id = if right_canonical {
            Vec::new()
        } else {
            self.build_right_id_envs(r_stop)
        };
        let contract = |l_mat: &[T], bond_idx: usize, dim: usize| -> f64 {
            if right_canonical {
                let mut tr = 0.0;
                for a in 0..dim {
                    tr += l_mat[a * dim + a].real_part();
                }
                tr
            } else {
                l_mat[..dim * dim]
                    .iter()
                    .zip(&r_id[bond_idx])
                    .map(|(&lv, &rv)| (lv * rv).real_part())
                    .sum()
            }
        };

        let mut tmp: Vec<T> = Vec::new();
        let mut m0: Vec<T> = Vec::new();
        let mut m1: Vec<T> = Vec::new();
        let mut l_id = vec![T::one()];
        let mut next_l: Vec<T> = Vec::new();
        for i in 0..(2 * r0) {
            let dl = self.q_bonds[i].len();
            let dr = self.q_bonds[i + 1].len();
            let dr2 = dr * dr;
            Self::step_left_channels_into(&l_id, &self.tensors[i], dl, dr, &mut tmp, &mut m0, &mut m1);
            next_l.resize(dr2, T::zero());
            for k in 0..dr2 {
                next_l[k] = m0[k] + m1[k];
            }
            std::mem::swap(&mut l_id, &mut next_l);
        }
        let i0a = 2 * r0;
        let dr0a = self.q_bonds[i0a + 1].len();
        let dr0a2 = dr0a * dr0a;
        Self::step_left_channels_into(&l_id, &self.tensors[i0a], self.q_bonds[i0a].len(), dr0a, &mut tmp, &mut m0, &mut m1);
        let l_id1: Vec<T> = (0..dr0a2).map(|k| m0[k] + m1[k]).collect();
        let l_o1: Vec<T> = (0..dr0a2).map(|k| (m0[k] - m1[k]).scale_real(0.5)).collect();

        let i0b = i0a + 1;
        let dr0b = self.q_bonds[i0b + 1].len();
        let dr0b2 = dr0b * dr0b;
        let mut im0: Vec<T> = Vec::new();
        let mut im1: Vec<T> = Vec::new();
        Self::step_left_channels_into(&l_id1, &self.tensors[i0b], dr0a, dr0b, &mut tmp, &mut im0, &mut im1);
        Self::step_left_channels_into(&l_o1, &self.tensors[i0b], dr0a, dr0b, &mut tmp, &mut m0, &mut m1);
        let l_id2: Vec<T> = (0..dr0b2).map(|k| im0[k] + im1[k]).collect();
        let norm2 = contract(&l_id2, r_stop, dr0b);
        if !norm2.is_finite() {
            return f64::NAN;
        }
        if norm2.abs() <= 1e-30 {
            return 0.0;
        }
        if dist == 0 {
            let l_fin: Vec<T> = (0..dr0b2)
                .map(|k| l_id2[k].scale_real(0.5) + (m0[k] - m1[k]))
                .collect();
            return contract(&l_fin, r_stop, dr0b) / norm2;
        }
        let mut l_op: Vec<T> = (0..dr0b2)
            .map(|k| (m0[k] + m1[k]) + (im0[k] - im1[k]).scale_real(0.5))
            .collect();
        for i in r_stop..(2 * r1) {
            let dl = self.q_bonds[i].len();
            let dr = self.q_bonds[i + 1].len();
            let dr2 = dr * dr;
            Self::step_left_channels_into(&l_op, &self.tensors[i], dl, dr, &mut tmp, &mut m0, &mut m1);
            next_l.resize(dr2, T::zero());
            for k in 0..dr2 {
                next_l[k] = m0[k] + m1[k];
            }
            std::mem::swap(&mut l_op, &mut next_l);
        }
        let i1a = 2 * r1;
        let dr1a = self.q_bonds[i1a + 1].len();
        let dr1a2 = dr1a * dr1a;
        Self::step_left_channels_into(&l_op, &self.tensors[i1a], self.q_bonds[i1a].len(), dr1a, &mut tmp, &mut m0, &mut m1);
        let l_done: Vec<T> = (0..dr1a2).map(|k| (m0[k] - m1[k]).scale_real(0.5)).collect();
        let l_cont: Vec<T> = (0..dr1a2).map(|k| m0[k] + m1[k]).collect();

        let i1b = i1a + 1;
        let dr1b = self.q_bonds[i1b + 1].len();
        let dr1b2 = dr1b * dr1b;
        Self::step_left_channels_into(&l_done, &self.tensors[i1b], dr1a, dr1b, &mut tmp, &mut im0, &mut im1);
        Self::step_left_channels_into(&l_cont, &self.tensors[i1b], dr1a, dr1b, &mut tmp, &mut m0, &mut m1);
        let l_fin: Vec<T> = (0..dr1b2)
            .map(|k| (im0[k] + im1[k]) + (m0[k] - m1[k]).scale_real(0.5))
            .collect();
        let val = contract(&l_fin, i1b + 1, dr1b);
        let sgn = if dist.is_multiple_of(2) { 1.0 } else { -1.0 };
        sgn * val / norm2
    }

    /// Correlador de Néel alternado de peldaños C_Néel(d) = (−1)^d ⟨(n_r − 1)(n_{r+d} − 1)⟩
    /// con n_r = n_{A,r} + n_{B,r} ∈ {0, 1, 2}, reutilizando entornos compartidos izquierda/derecha.
    pub fn rung_neel_correlator(&self, r0: usize, dist: usize) -> f64 {
        self.rung_neel_correlator_impl(r0, dist, false)
    }

    /// Vía rápida de `rung_neel_correlator` para estados en forma canónica derecha (`R[i] = I`,
    /// p. ej. salida directa de `run_u1_dmrg`), evitando reconstruir `r_id` en O(L · χ³).
    pub fn rung_neel_correlator_right_canonical(&self, r0: usize, dist: usize) -> f64 {
        self.rung_neel_correlator_impl(r0, dist, true)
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
        crate::util::von_neumann_entropy_from_sv(svs, true)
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
        if l == 0 || l > 1024 {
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
            if !mps.right_canonicalize_bond(i, true, false) {
                return Self::product_u1(l, q_target);
            }
        }
        mps
    }
}

/// Estima la huella total de memoria (bytes) de `run_u1_dmrg`: entornos L/R (`2·L·D_w·χ²`),
/// `U1HeffScratch` (`(3·D_w + 1)·4·χ²`), tablas de `U1TwoSiteCtx` (`D_w·4·χ²·u32`) y `LanczosWorkspace` (`19·4·χ²`).
pub(crate) fn estimate_u1_dmrg_bytes(l: usize, max_dw: usize, chi_max: usize) -> Option<usize> {
    let chi2 = chi_max.checked_mul(chi_max)?;
    let f64_sz = std::mem::size_of::<f64>();
    let env_bytes = l
        .checked_mul(2)?
        .checked_mul(max_dw)?
        .checked_mul(chi2)?
        .checked_mul(f64_sz)?;
    let scratch_bytes = max_dw
        .checked_mul(3)?
        .checked_add(1)?
        .checked_mul(4)?
        .checked_mul(chi2)?
        .checked_mul(f64_sz)?;
    let ctx_bytes = max_dw
        .checked_mul(4)?
        .checked_mul(chi2)?
        .checked_mul(std::mem::size_of::<u32>())?;
    let lanczos_bytes = 19usize
        .checked_mul(4)?
        .checked_mul(chi2)?
        .checked_mul(f64_sz)?;
    env_bytes
        .checked_add(scratch_bytes)?
        .checked_add(ctx_bytes)?
        .checked_add(lanczos_bytes)
}

/// DMRG variacional de dos sitios con conservación estricta de simetría U(1) por bloques de carga
/// (Lanczos DGKS restringido al subespacio de carga exacta + SVD independiente por bloque q_mid).
pub fn run_u1_dmrg(mpo: &U1Mpo, chi_max: usize, sweeps: usize) -> (f64, U1Mps) {
    if !validate_u1_mpo(mpo) {
        return (f64::NAN, U1Mps::seed_u1(0, 0));
    }
    let l = mpo.sites.len();
    if chi_max == 0 {
        return (0.0, U1Mps::seed_u1(l, 0x18C0_4242 ^ (l as u64 * 131)));
    }
    let chi_max = chi_max.clamp(1, 256);
    let max_dw = mpo.sites.iter().map(|s| s.dl.max(s.dr)).max().unwrap_or(1);
    #[cfg(target_arch = "wasm32")]
    let max_total_env_bytes: usize = 128 * 1024 * 1024;
    #[cfg(not(target_arch = "wasm32"))]
    let max_total_env_bytes: usize = 1024 * 1024 * 1024;
    let env_budget_ok =
        estimate_u1_dmrg_bytes(l, max_dw, chi_max).is_some_and(|b| b <= max_total_env_bytes);
    if !env_budget_ok {
        return (f64::NAN, U1Mps::seed_u1(0, 0));
    }
    let total_sweeps = sweeps.clamp(1, 64);
    let mut mps = U1Mps::seed_u1(l, 0x18C0_4242 ^ (l as u64 * 131));

    let mut l_env: Vec<Vec<f64>> = vec![Vec::new(); l + 1];
    let mut r_env: Vec<Vec<f64>> = vec![Vec::new(); l + 1];
    l_env[0] = vec![1.0];
    r_env[l] = vec![1.0];
    let mut scratch = U1HeffScratch::<f64>::new();
    let mut ctx = U1TwoSiteCtx::<f64>::new();
    let mut lanczos_ws = LanczosWorkspace::new();
    let mut psi_opt: Vec<f64> = Vec::new();
    let mut v0_buf: Vec<f64> = Vec::new();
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
                mps.poison_nan();
                return (f64::NAN, mps);
            }
            u1_contract_two_site_into(&mps.tensors[i], &mps.tensors[i + 1], dl, dm, dr, &ctx.valid, &mut v0_buf);
            let e_bond = lanczos_real_ground_into(
                n_val,
                &v0_buf,
                18,
                &mut lanczos_ws,
                &mut psi_opt,
                |x, y| {
                    u1_apply_two_site_heff(&ctx, x, y, &mut scratch);
                },
            );
            if !e_bond.is_finite() {
                mps.poison_nan();
                return (f64::NAN, mps);
            }
            if e_bond < e_best {
                e_best = e_bond;
            }
            let Some((new_q, new_a, new_b, s_vec)) = u1_svd_split_two_site(
                &mps.q_bonds[i],
                &mps.q_bonds[i + 2],
                &ctx.valid,
                &psi_opt[..n_val],
                chi_max,
                going_right,
                &mut scratch,
            ) else {
                mps.poison_nan();
                return (f64::NAN, mps);
            };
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
    // Energía variacional exacta ⟨ψ|H|ψ⟩ del estado truncado final en forma canónica derecha.
    // Si `e_var` no es finito, propagar `NaN` explícitamente (coherente con `dmrg.rs`) en lugar de
    // devolver un `e_best` obsoleto junto con un MPS corrupto.
    let mut e_var_buf = Vec::with_capacity(1);
    u1_update_right_into(&r_env[1], &mps.tensors[0], 1, mps.q_bonds[1].len(), &mpo.sites[0], &mut scratch, &mut e_var_buf);
    let e_var = e_var_buf[0];
    let _ = e_best;
    if !e_var.is_finite() {
        mps.poison_nan();
        return (f64::NAN, mps);
    }
    (e_var, mps)
}
