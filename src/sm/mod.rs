//! Una generación (o tres) del modelo estándar, clásica (§2.21 y §2.22): el Dirac 3D de §2.16 en la
//! base de quiralidad, donde cada salto T_a = exp(−iα_a·k_a) actúa como exp(−iσ_a·k_a) sobre los
//! espinores dextrógiros y como exp(+iσ_a·k_a) sobre los levógiros. Los saltos nunca mezclan L y R:
//! cada quiralidad lleva su propia representación gauge.
//! - Campos de Weyl por generación: L = (ν_L, e_L) (doblete, Y = −½), e_R (Y = −1), Q_L = (u_L, d_L)
//!   (doblete × 3 colores, Y = 1/6), u_R (Y = 2/3) y d_R (Y = −1/3): 30 amplitudes por celda.
//! - El salto hacia +a lleva U₂ (dobletes), U₃ (color) y e^{ig′Y·A}; hacia −a, sus adjuntos. Las
//!   corrientes de cada eje se toman antes de su salto y empujan Ẽ₂ (−g²J), Ẽ₃ (−g_s²J) y E_Y (−J).
//! - Las masas salen del doblete de Higgs Φ de §2.12 (Y = ½): con Φ fijo, el término de Yukawa es
//!   una rotación local de ángulo y·|Φ| entre el singlete y la componente del doblete a lo largo de
//!   Φ (Φ̃ = iσ₂Φ* para el u). El mismo paso empuja al Higgs, Π ← Π − ∫∂E_Y/∂Φ* dt, integrado de
//!   forma exacta: como E_Y es invariante gauge, la carga total se conserva celda a celda y la ley de
//!   Gauss sigue exacta. Con tres generaciones, la SVD Y = W·diag(y)·V† separa el flujo en tres.
//!
//! Es clásico: un campo por especie, sin estadística de Fermi ni mar de Dirac, y los dobladores de la
//! caminata (los nodos de las dos quiralidades) también ven a los W.

mod api;
mod dynamics;
mod setup;
mod spectrum;

pub use spectrum::random_unitary;

use crate::linalg::{m2_dag, m2_id, m2_mul, svd_complex_tall, M2};
use crate::spinor::{cx, pauli_eigenbasis};
use crate::sun::{Mat, Quat, C};
use crate::yangmills::YmField;

/// Amplitudes complejas por generación.
pub const NGF: usize = 30;

#[derive(Clone, Copy)]
pub struct FieldDef {
    pub off: usize,
    pub ni: usize,
    pub nc: usize,
    pub y: f64,
    pub right: bool,
}

/// L, e_R, Q_L, u_R, d_R (índice: off + s·(ni·nc) + i·nc + c).
pub const FIELDS: [FieldDef; 5] = [
    FieldDef { off: 0, ni: 2, nc: 1, y: -0.5, right: false },
    FieldDef { off: 4, ni: 1, nc: 1, y: -1.0, right: true },
    FieldDef { off: 6, ni: 2, nc: 3, y: 1.0 / 6.0, right: false },
    FieldDef { off: 18, ni: 1, nc: 3, y: 2.0 / 3.0, right: true },
    FieldDef { off: 24, ni: 1, nc: 3, y: -1.0 / 3.0, right: true },
];

/// Especies de `inject_sm_packet`: (campo, componente de isospín).
pub const SPECIES: [(usize, usize); 7] = [(0, 0), (0, 1), (1, 0), (2, 0), (2, 1), (3, 0), (4, 0)];

pub struct Sm {
    pub active: bool,
    pub ng: usize,
    pub quarks: bool,
    pub colour_dynamic: bool,
    pub bosons_dynamic: bool,
    pub reaction: bool,
    pub g: f64,
    pub gp: f64,
    pub gs: f64,
    /// Por sector (e, d, u): valores singulares, W y V (ng × ng, fila mayor) y la matriz Y.
    pub ys: [Vec<f64>; 3],
    pub wm: [Vec<C>; 3],
    pub vm: [Vec<C>; 3],
    pub ymat: [Vec<C>; 3],
    pub psi: Vec<f64>,
    pub tmp: Vec<f64>,
    pub ym3: YmField,
    pub g3_ref: Vec<f64>,
    pub seq: [Vec<usize>; 2],
    pub mat_in: [Vec<M2>; 2],
    pub mat_out: [M2; 2],
    pub ckm: Vec<f64>,
    pub zcell: Vec<C>,
    /// Campo externo opcional de bosón Z' con cambio de sabor b_L ↔ s_L (Fase 14, BSM).
    pub zp_active: bool,
    pub zp_axis: usize,
    pub zp_theta_bs: f64,
    pub zp_theta_mu: f64,
    pub zp_u_d: [C; 9],
    pub zp_u_l: [C; 9],
    /// Búferes scratch reutilizables para `sm_hop_axis` (evitan asignaciones por paso).
    pub(crate) hop_scratch: SmHopScratch,
}

/// Enlace de un salto: U₂ como cuaternión compacto (32 B), U₃ (con color dinámico) y las fases de U(1)_Y.
#[derive(Clone, Copy)]
pub(crate) struct HopLink {
    pub(super) u2: Quat,
    pub(super) u3: Option<Mat>,
    pub(super) ph: [C; 5],
}

#[derive(Default)]
pub(crate) struct SmHopScratch {
    pub(crate) row_a: Vec<HopLink>,
    pub(crate) row_b: Vec<HopLink>,
    pub(crate) plane: Vec<HopLink>,
    pub(crate) plane_last: Vec<HopLink>,
}

impl SmHopScratch {
    /// Pre-asigna los búferes scratch de `sm_hop_axis` de forma falible al activar el SM (P1-6).
    pub(crate) fn try_new(w: usize, h: usize, d: usize) -> Option<Self> {
        let wh = w.checked_mul(h)?;
        let mut row_a = Vec::new();
        let mut row_b = Vec::new();
        let mut plane = Vec::new();
        let mut plane_last = Vec::new();
        row_a.try_reserve_exact(w).ok()?;
        row_b.try_reserve_exact(w).ok()?;
        plane.try_reserve_exact(wh).ok()?;
        if d > 1 {
            plane_last.try_reserve_exact(wh).ok()?;
        }
        Some(SmHopScratch { row_a, row_b, plane, plane_last })
    }
}

impl HopLink {
    #[inline(always)]
    pub(super) fn with_conj_ph(self) -> Self {
        HopLink {
            u2: self.u2,
            u3: self.u3,
            ph: self.ph.map(|z| z.conj()),
        }
    }
}

/// Campos eléctricos mutables sobre los que se restan directamente las corrientes de cada salto
/// (sin reservar búferes duplicados `jy`/`j2`/`j3`/`theta`).
pub(super) struct SmCurrents<'a> {
    pub(super) em_e: &'a mut [f64],
    pub(super) ym_e: &'a mut [f64],
    pub(super) ym3_e: &'a mut [f64],
}

impl Sm {
    pub fn new() -> Self {
        Sm {
            active: false,
            ng: 1,
            quarks: true,
            colour_dynamic: true,
            bosons_dynamic: true,
            reaction: true,
            g: 0.6,
            gp: 0.4,
            gs: 0.8,
            ys: [vec![0.4], vec![0.3], vec![0.5]],
            wm: [vec![cx(1.0, 0.0)], vec![cx(1.0, 0.0)], vec![cx(1.0, 0.0)]],
            vm: [vec![cx(1.0, 0.0)], vec![cx(1.0, 0.0)], vec![cx(1.0, 0.0)]],
            ymat: [vec![cx(0.4, 0.0)], vec![cx(0.3, 0.0)], vec![cx(0.5, 0.0)]],
            psi: Vec::new(),
            tmp: Vec::new(),
            ym3: YmField::new_minimal(3, 3, 0),
            g3_ref: Vec::new(),
            seq: [vec![0, 1, 2], vec![2, 1, 0]],
            mat_in: [Vec::new(), Vec::new()],
            mat_out: [m2_id(); 2],
            ckm: vec![0.0; 10],
            zcell: Vec::new(),
            zp_active: false,
            zp_axis: 2,
            zp_theta_bs: 0.0,
            zp_theta_mu: 0.0,
            zp_u_d: [cx(0.0, 0.0); 9],
            zp_u_l: [cx(0.0, 0.0); 9],
            hop_scratch: SmHopScratch::default(),
        }
    }

    pub(super) fn rebuild(&mut self) {
        for p in 0..2 {
            let mut prev: M2 = m2_id();
            let mut mats = Vec::with_capacity(self.seq[p].len());
            for &a in &self.seq[p] {
                let raw = pauli_eigenbasis(a);
                let v: M2 = [raw[0][0], raw[0][1], raw[1][0], raw[1][1]];
                mats.push(m2_mul(&m2_dag(&v), &prev));
                prev = v;
            }
            self.mat_in[p] = mats;
            self.mat_out[p] = prev;
        }
    }
}

/// SVD de una matriz compleja n × n (fila mayor): Y = W·diag(y)·V†, con y creciente, delegada a
/// la SVD de Jacobi compleja de `crate::linalg::svd_complex_tall` (exacta incluso en subespacios
/// degenerados o matrices de rango deficiente, sin cuadrar el número de condición).
pub fn svd(y: &[C], n: usize) -> (Vec<f64>, Vec<C>, Vec<C>) {
    if n == 0 || y.len() < n * n {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let (u_desc, s_desc, vdag_desc) = svd_complex_tall(y, n, n);
    let mut sv = vec![0.0f64; n];
    let mut w = vec![cx(0.0, 0.0); n * n];
    let mut v = vec![cx(0.0, 0.0); n * n];
    for col in 0..n {
        let src = n - 1 - col;
        sv[col] = s_desc[src];
        for r in 0..n {
            w[r * n + col] = u_desc[r * n + src];
            v[r * n + col] = vdag_desc[src * n + r].conj();
        }
    }
    (sv, w, v)
}

/// Integrales de la rotación de Yukawa en [0, 1]: (sin μ/μ, (1 − cos μ)/μ, ∫cos², ∫sin², ∫sin·cos).
/// Usa series de Taylor para `|μ| < 1e-2` y `2·sin²(μ/2)/μ` fuera de ese entorno para evitar toda
/// cancelación catastrófica cerca de `μ = 0`.
pub(super) fn rot_integrals(mu: f64) -> (f64, f64, f64, f64, f64) {
    if mu.abs() < 1e-2 {
        let m2 = mu * mu;
        let f1 = 1.0 - m2 * (1.0 / 6.0 - m2 * (1.0 / 120.0 - m2 / 5040.0));
        let f2 = mu * (0.5 - m2 * (1.0 / 24.0 - m2 * (1.0 / 720.0 - m2 / 40320.0)));
        let is2 = m2 * (1.0 / 3.0 - m2 * (2.0 / 45.0 - m2 * (2.0 / 315.0 - m2 * (1.0 / 2835.0))));
        let ic2 = 1.0 - is2;
        let ics = mu * (0.5 - m2 * (1.0 / 6.0 - m2 * (1.0 / 45.0 - m2 / 630.0)));
        return (f1, f2, ic2, is2, ics);
    }
    let s = mu.sin();
    let sh = (0.5 * mu).sin();
    let s2 = (2.0 * mu).sin() / (4.0 * mu);
    (s / mu, 2.0 * sh * sh / mu, 0.5 + s2, 0.5 - s2, s * s / (2.0 * mu))
}

/// Parámetros precalculados por generación de una rotación de Yukawa a `|Φ|` fijo en la celda.
#[derive(Clone, Copy)]
pub(super) struct YukawaRot {
    pub(super) active: bool,
    pub(super) y: f64,
    pub(super) sn: f64,
    pub(super) cs: f64,
    pub(super) f1: f64,
    pub(super) f2: f64,
    pub(super) ic2: f64,
    pub(super) is2: f64,
    pub(super) ics: f64,
}

/// Rotación de Yukawa de un par (D doblete, S singlete) con dirección normalizada `n = Φ_e / |Φ|`
/// y trigonométricas/integrales precalculadas en `rot`; suma −y·∫∂E/∂Φ* a `dpi`.
#[inline(always)]
pub(super) fn yukawa_pair_precomp(
    d: [C; 2],
    s0: C,
    n: [C; 2],
    rot: &YukawaRot,
    tilde: bool,
    dpi: &mut [C; 2],
    push: bool,
) -> ([C; 2], C) {
    if !rot.active {
        return (d, s0);
    }
    let chi0 = n[0].conj() * d[0] + n[1].conj() * d[1];
    let dperp = [d[0] - n[0] * chi0, d[1] - n[1] * chi0];
    let i = cx(0.0, 1.0);
    let chi1 = chi0 * rot.cs - i * rot.sn * s0;
    let s1 = s0 * rot.cs - i * rot.sn * chi0;
    let dn = [dperp[0] + n[0] * chi1, dperp[1] + n[1] * chi1];
    if push {
        let (a2, b2) = (chi0.norm_sqr(), s0.norm_sqr());
        if !tilde {
            // X_i = ∫ S*·D_i;  ΔΠ_i = −y·X_i
            let ints = s0.conj() * rot.f1 + i * chi0.conj() * rot.f2;
            let intx = s0.conj() * chi0 * rot.ic2 + chi0.conj() * s0 * rot.is2 + i * (a2 - b2) * rot.ics;
            for k in 0..2 {
                dpi[k] -= (dperp[k] * ints + n[k] * intx) * rot.y;
            }
        } else {
            // Y_i = ∫ D_i*·S;  ΔΠ_1 = +y·Y_2,  ΔΠ_2 = −y·Y_1
            let ints = s0 * rot.f1 - i * chi0 * rot.f2;
            let intx = chi0.conj() * s0 * rot.ic2 + s0.conj() * chi0 * rot.is2 - i * (a2 - b2) * rot.ics;
            let yy = [dperp[0].conj() * ints + n[0].conj() * intx, dperp[1].conj() * ints + n[1].conj() * intx];
            dpi[0] += yy[1] * rot.y;
            dpi[1] -= yy[0] * rot.y;
        }
    }
    (dn, s1)
}
