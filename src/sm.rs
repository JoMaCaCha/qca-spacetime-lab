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

use crate::linalg::{
    complete_complex_isometry, eig, m2_apply, m2_dag, m2_id, m2_mul, orthonormalize_columns, svd_complex_tall, M2,
};
use crate::rng::SplitMix64;
use crate::spinor::{cx, pauli_eigenbasis};
use crate::sun::{quat_apply_dag_doublet, quat_apply_doublet, Mat, Quat, C};
use crate::util::min_image;
use crate::yangmills::YmField;
use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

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
    u2: Quat,
    u3: Option<Mat>,
    ph: [C; 5],
}

#[derive(Default)]
pub(crate) struct SmHopScratch {
    pub(crate) row_a: Vec<HopLink>,
    pub(crate) row_b: Vec<HopLink>,
    pub(crate) plane: Vec<HopLink>,
    pub(crate) plane_last: Vec<HopLink>,
}

impl HopLink {
    #[inline(always)]
    fn with_conj_ph(self) -> Self {
        HopLink {
            u2: self.u2,
            u3: self.u3,
            ph: self.ph.map(|z| z.conj()),
        }
    }
}

/// Campos eléctricos mutables sobre los que se restan directamente las corrientes de cada salto
/// (sin reservar búferes duplicados `jy`/`j2`/`j3`/`theta`).
struct SmCurrents<'a> {
    em_e: &'a mut [f64],
    ym_e: &'a mut [f64],
    ym3_e: &'a mut [f64],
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

    fn rebuild(&mut self) {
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
fn rot_integrals(mu: f64) -> (f64, f64, f64, f64, f64) {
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
struct YukawaRot {
    active: bool,
    y: f64,
    sn: f64,
    cs: f64,
    f1: f64,
    f2: f64,
    ic2: f64,
    is2: f64,
    ics: f64,
}

/// Rotación de Yukawa de un par (D doblete, S singlete) con dirección normalizada `n = Φ_e / |Φ|`
/// y trigonométricas/integrales precalculadas en `rot`; suma −y·∫∂E/∂Φ* a `dpi`.
#[inline(always)]
fn yukawa_pair_precomp(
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

impl QuantumSpacetimeUniverse {
    #[inline(always)]
    fn sm_nt(&self) -> usize {
        NGF * self.sm.ng
    }

    /// Zancada espectral por generación: 30 con quarks, 6 solo leptones (evita modos fantasma).
    #[inline(always)]
    fn sm_spec_ngf(&self) -> usize {
        if self.sm.quarks { NGF } else { 6 }
    }

    #[inline(always)]
    fn sm_spec_fields(&self) -> &'static [FieldDef] {
        if self.sm.quarks { &FIELDS } else { &FIELDS[..2] }
    }

    /// Paso de Yukawa de una celda (amplitudes `z`, NGF·ng complejos) con Φ fijo; empuja `dpi`.
    pub(crate) fn sm_yukawa_cell(&self, z: &mut [C], phi: [C; 2], dpi: &mut [C; 2], push: bool) {
        self.sm_yukawa_cell_stride(z, phi, dpi, push, NGF);
    }

    /// Paso de Yukawa con zancada por generación `ngf` (`NGF` en malla, `6` en espectro solo leptones).
    /// Precalcula `n = Φ_e / |Φ|` y los ángulos/integrales de rotación una vez por sector y generación,
    /// y especializa `ng == 1` sin copias ni bucles 3×3 de cambio de base.
    fn sm_yukawa_cell_stride(&self, z: &mut [C], phi: [C; 2], dpi: &mut [C; 2], push: bool, ngf: usize) {
        let nrm = (phi[0].norm_sqr() + phi[1].norm_sqr()).sqrt();
        if nrm < 1e-300 {
            return;
        }
        let inv_nrm = 1.0 / nrm;
        let n_plain = [phi[0] * inv_nrm, phi[1] * inv_nrm];
        let n_tilde = [phi[1].conj() * inv_nrm, -phi[0].conj() * inv_nrm];
        let ng = self.sm.ng;
        // (sector, campo doblete, campo singlete, tilde)
        let sectors: &[(usize, usize, usize, bool)] = if self.sm.quarks { &[(0, 0, 1, false), (1, 2, 4, false), (2, 2, 3, true)] } else { &[(0, 0, 1, false)] };
        for &(sec, fd, fs, tilde) in sectors {
            let (dd, ss) = (FIELDS[fd], FIELDS[fs]);
            let ncol = dd.nc;
            let (w, v, ys) = (&self.sm.wm[sec], &self.sm.vm[sec], &self.sm.ys[sec]);
            let n_vec = if tilde { n_tilde } else { n_plain };
            let mut rots = [YukawaRot {
                active: false,
                y: 0.0,
                sn: 0.0,
                cs: 1.0,
                f1: 1.0,
                f2: 0.0,
                ic2: 1.0,
                is2: 0.0,
                ics: 0.0,
            }; 3];
            let mut any_active = false;
            for (k, rot) in rots.iter_mut().enumerate().take(ng) {
                let y = ys[k];
                if y != 0.0 {
                    any_active = true;
                    let mu = y * nrm;
                    let (sn, cs) = mu.sin_cos();
                    let (f1, f2, ic2, is2, ics) = if push { rot_integrals(mu) } else { (1.0, 0.0, 1.0, 0.0, 0.0) };
                    *rot = YukawaRot { active: true, y, sn, cs, f1, f2, ic2, is2, ics };
                }
            }
            if !any_active {
                continue;
            }
            if ng == 1 {
                let w0 = w[0];
                let v0 = v[0];
                let trivial_phase = w0 == cx(1.0, 0.0) && v0 == cx(1.0, 0.0);
                let rot0 = &rots[0];
                for s in 0..2 {
                    let d_base = dd.off + s * (2 * ncol);
                    let s_base = ss.off + s * ss.nc;
                    for c in 0..ncol {
                        let i0 = d_base + c;
                        let i1 = d_base + ncol + c;
                        let is = s_base + c;
                        if trivial_phase {
                            let (dn, sn) = yukawa_pair_precomp([z[i0], z[i1]], z[is], n_vec, rot0, tilde, dpi, push);
                            z[i0] = dn[0];
                            z[i1] = dn[1];
                            z[is] = sn;
                        } else {
                            let wc = w0.conj();
                            let vc = v0.conj();
                            let (dn, sn) = yukawa_pair_precomp([wc * z[i0], wc * z[i1]], vc * z[is], n_vec, rot0, tilde, dpi, push);
                            z[i0] = w0 * dn[0];
                            z[i1] = w0 * dn[1];
                            z[is] = v0 * sn;
                        }
                    }
                }
                continue;
            }
            for s in 0..2 {
                for c in 0..ncol {
                    // D_g (2) y S_g por generación, rotados a la base de masas
                    let mut dg = [[cx(0.0, 0.0); 2]; 3];
                    let mut sg = [cx(0.0, 0.0); 3];
                    for g in 0..ng {
                        for iso in 0..2 {
                            dg[g][iso] = z[g * ngf + dd.off + s * (2 * ncol) + iso * ncol + c];
                        }
                        sg[g] = z[g * ngf + ss.off + s * ss.nc + c];
                    }
                    let mut dp = [[cx(0.0, 0.0); 2]; 3];
                    let mut sp = [cx(0.0, 0.0); 3];
                    for k in 0..ng {
                        for g in 0..ng {
                            for iso in 0..2 {
                                dp[k][iso] += w[g * ng + k].conj() * dg[g][iso];
                            }
                            sp[k] += v[g * ng + k].conj() * sg[g];
                        }
                    }
                    for k in 0..ng {
                        let (dn, sn) = yukawa_pair_precomp(dp[k], sp[k], n_vec, &rots[k], tilde, dpi, push);
                        dp[k] = dn;
                        sp[k] = sn;
                    }
                    for g in 0..ng {
                        let mut dsum = [cx(0.0, 0.0); 2];
                        let mut ssum = cx(0.0, 0.0);
                        for k in 0..ng {
                            for iso in 0..2 {
                                dsum[iso] += w[g * ng + k] * dp[k][iso];
                            }
                            ssum += v[g * ng + k] * sp[k];
                        }
                        for iso in 0..2 {
                            z[g * ngf + dd.off + s * (2 * ncol) + iso * ncol + c] = dsum[iso];
                        }
                        z[g * ngf + ss.off + s * ss.nc + c] = ssum;
                    }
                }
            }
        }
    }

    fn sm_apply_spin(&self, psi: &mut [f64], m: &M2) {
        let nt = self.sm_nt();
        let nfields = if self.sm.quarks { 5 } else { 2 };
        for cell in 0..self.n {
            for g in 0..self.sm.ng {
                for f in FIELDS.iter().take(nfields) {
                    let blk = f.ni * f.nc;
                    let base = cell * nt + g * NGF + f.off;
                    for j in 0..blk {
                        let (p0, p1) = (2 * (base + j), 2 * (base + blk + j));
                        let [na, nb] = m2_apply(m, [cx(psi[p0], psi[p0 + 1]), cx(psi[p1], psi[p1 + 1])]);
                        psi[p0] = na.re;
                        psi[p0 + 1] = na.im;
                        psi[p1] = nb.re;
                        psi[p1 + 1] = nb.im;
                    }
                }
            }
        }
    }

    /// Dirección del salto de la componente s′ (base propia de σ_a) de un campo: R, +1 avanza;
    /// L, el salto es exp(+iσ_a·k_a), así que +1 retrocede.
    #[inline(always)]
    fn sm_dir(f: &FieldDef, s: usize) -> i32 {
        let base = if s == 0 { 1 } else { -1 };
        if f.right {
            base
        } else {
            -base
        }
    }

    /// Enlace de un salto con sus fases: U₂, U₃ y e^{±iY·θ} de las cinco hipercargas.
    /// Todas las hipercargas son múltiplos enteros de 1/6 (−1/2, −1, +1/6, +2/3, −1/3), por lo que
    /// una sola evaluación trigonométrica `u1 = exp(i·sign·θ/6)` evita 5 llamadas a `sin_cos`.
    #[inline(always)]
    fn sm_hop_link(&self, l: usize, theta: f64, sign: f64, colour: bool) -> HopLink {
        let u1 = C::from_polar(1.0, sign * theta / 6.0); // Y = +1/6
        let u2 = u1 * u1;                                // Y = +1/3
        let u3 = u2 * u1;                                // Y = +1/2
        let u4 = u2 * u2;                                // Y = +2/3
        let u6 = u3 * u3;                                // Y = +1
        // FIELDS order: 0: L (Y=-1/2), 1: e_R (Y=-1), 2: Q_L (Y=+1/6), 3: u_R (Y=+2/3), 4: d_R (Y=-1/3)
        let ph = [u3.conj(), u6.conj(), u1, u4, u2.conj()];
        HopLink { u2: self.ym.link_quat(l), u3: if colour { Some(self.sm.ym3.link(l)) } else { None }, ph }
    }

    /// Salto de un eje con las corrientes, enlace por enlace. Para la celda r: lo que avanza llega de
    /// r − â con U(r − â) y lo que retrocede, de r + â con U(r)†. Las corrientes del enlace (a, r) se
    /// toman antes del salto y se restan directamente sobre `em_e`, `ym_e` y `ym3_e`.
    fn sm_hop_axis(
        &self,
        src: &[f64],
        dst: &mut [f64],
        a: usize,
        mut currents: Option<&mut SmCurrents<'_>>,
        scratch: &mut SmHopScratch,
    ) {
        let n = self.n;
        let nt = self.sm_nt();
        let colour = self.sm.quarks && self.sm.colour_dynamic;
        let has_cur = currents.is_some();
        let cur3 = has_cur && colour;
        let nfields = if self.sm.quarks { 5 } else { 2 };
        let alg2 = &self.ym.alg;
        let alg3 = &self.sm.ym3.alg;
        let gp = self.sm.gp;
        let g2 = self.sm.g * self.sm.g;
        let gs2 = self.sm.gs * self.sm.gs;
        let mut t = [0.0f64; 8];
        // ρ₃ = Σ ±ψψ† del enlace: J₃^c = Tr(T^c·ρ₃) se proyecta una sola vez por enlace
        let mut rho3 = Mat::zero(3);
        let load = |cell: usize, base: usize, blk: usize| -> [C; 6] {
            let mut v = [cx(0.0, 0.0); 6];
            let o = 2 * (cell * nt + base);
            for (j, vj) in v.iter_mut().enumerate().take(blk) {
                *vj = cx(src[o + 2 * j], src[o + 2 * j + 1]);
            }
            v
        };
        let (w, h, d) = (self.w, self.h, self.d);
        if w == 0 || h == 0 || d == 0 {
            return;
        }
        let mut hop_cell = |i: usize, im: usize, ip: usize, l: usize, fwd: &HopLink, cur: &HopLink| {
            let bwd = cur.with_conj_ph();
            let mut jy_l = 0.0f64;
            let mut j2_l = [0.0f64; 3];
            if cur3 {
                rho3.a = [cx(0.0, 0.0); 9];
            }
            for g in 0..self.sm.ng {
                for (fi, f) in FIELDS.iter().enumerate().take(nfields) {
                    let blk = f.ni * f.nc;
                    for s in 0..2 {
                        let dir = Self::sm_dir(f, s);
                        let base = g * NGF + f.off + s * blk;
                        let (mut v, k, dag) = if dir > 0 {
                            (load(im, base, blk), fwd, false)
                        } else {
                            (load(ip, base, blk), &bwd, true)
                        };
                        if f.ni == 2 {
                            for c in 0..f.nc {
                                let r = if dag {
                                    quat_apply_dag_doublet(&k.u2, [v[c], v[f.nc + c]])
                                } else {
                                    quat_apply_doublet(&k.u2, [v[c], v[f.nc + c]])
                                };
                                v[c] = r[0];
                                v[f.nc + c] = r[1];
                            }
                        }
                        if let (3, Some(u3)) = (f.nc, &k.u3) {
                            for iso in 0..f.ni {
                                let wv = [v[iso * 3], v[iso * 3 + 1], v[iso * 3 + 2]];
                                let r = if dag { u3.apply_dag(&wv) } else { u3.apply(&wv) };
                                v[iso * 3..iso * 3 + 3].copy_from_slice(&r);
                            }
                        }
                        let ph = k.ph[fi];
                        let o = 2 * (i * nt + base);
                        for (j, &vj) in v.iter().enumerate().take(blk) {
                            let z = vj * ph;
                            dst[o + 2 * j] = z.re;
                            dst[o + 2 * j + 1] = z.im;
                        }
                        if has_cur {
                            // lo que sale de r hacia +a, sin transportar; lo que llega de r + â, ya en el marco de r
                            let (c, sg) = if dir > 0 { (load(i, base, blk), 1.0) } else { (v, -1.0) };
                            let nrm: f64 = c[..blk].iter().map(|z| z.norm_sqr()).sum();
                            jy_l += sg * gp * f.y * nrm;
                            if f.ni == 2 {
                                for cc in 0..f.nc {
                                    alg2.charge(&[c[cc], c[f.nc + cc], cx(0.0, 0.0)], &mut t);
                                    for (j2q, &tq) in j2_l.iter_mut().zip(&t) {
                                        *j2q += sg * tq;
                                    }
                                }
                            }
                            if cur3 && f.nc == 3 {
                                for iso in 0..f.ni {
                                    let wv = &c[iso * 3..iso * 3 + 3];
                                    for (r, &w_r) in wv.iter().enumerate() {
                                        let wr = w_r * sg;
                                        for (dst_r, &wq) in rho3.a[r * 3..r * 3 + 3].iter_mut().zip(wv.iter()) {
                                            *dst_r += wr * wq.conj();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(cur_e) = currents.as_deref_mut() {
                cur_e.em_e[l] -= jy_l;
                for (q, &j2q) in j2_l.iter().enumerate() {
                    cur_e.ym_e[l * 3 + q] -= g2 * j2q;
                }
                if cur3 {
                    for q in 0..8 {
                        cur_e.ym3_e[l * 8 + q] -= gs2 * alg3.tr_t(q, &rho3).re;
                    }
                }
            }
        };
        // Recorrido siempre en orden contiguo (z, y, x) para mantener localidad de caché en `src`/`dst`.
        match a {
            0 => {
                for z in 0..d {
                    for y in 0..h {
                        let row = (z * h + y) * w;
                        let last_l = row + (w - 1);
                        let last_link = self.sm_hop_link(last_l, gp * self.em.a[last_l], 1.0, colour);
                        let mut fwd = last_link;
                        for x in 0..w {
                            let i = row + x;
                            let im = row + if x == 0 { w - 1 } else { x - 1 };
                            let ip = row + if x + 1 == w { 0 } else { x + 1 };
                            let cur = if x + 1 == w {
                                last_link
                            } else {
                                self.sm_hop_link(i, gp * self.em.a[i], 1.0, colour)
                            };
                            hop_cell(i, im, ip, i, &fwd, &cur);
                            fwd = cur;
                        }
                    }
                }
            }
            1 => {
                let prev_row = &mut scratch.row_a;
                let last_row = &mut scratch.row_b;
                prev_row.clear();
                last_row.clear();
                if prev_row.try_reserve(w).is_err() || last_row.try_reserve(w).is_err() {
                    return;
                }
                for z in 0..d {
                    prev_row.clear();
                    let last_y_row = (z * h + (h - 1)) * w;
                    for x in 0..w {
                        let l = n + last_y_row + x;
                        prev_row.push(self.sm_hop_link(l, gp * self.em.a[l], 1.0, colour));
                    }
                    last_row.clear();
                    last_row.extend_from_slice(prev_row);
                    for y in 0..h {
                        let ym = if y == 0 { h - 1 } else { y - 1 };
                        let yp = if y + 1 == h { 0 } else { y + 1 };
                        let row = (z * h + y) * w;
                        let row_m = (z * h + ym) * w;
                        let row_p = (z * h + yp) * w;
                        for x in 0..w {
                            let i = row + x;
                            let l = n + i;
                            let fwd = prev_row[x];
                            let cur = if y + 1 == h {
                                last_row[x]
                            } else {
                                self.sm_hop_link(l, gp * self.em.a[l], 1.0, colour)
                            };
                            hop_cell(i, row_m + x, row_p + x, l, &fwd, &cur);
                            prev_row[x] = cur;
                        }
                    }
                }
            }
            _ => {
                let wh = w * h;
                let prev_plane = &mut scratch.plane;
                let last_plane = &mut scratch.plane_last;
                prev_plane.clear();
                last_plane.clear();
                if prev_plane.try_reserve(wh).is_err() || (d > 1 && last_plane.try_reserve(wh).is_err()) {
                    return;
                }
                let last_z_plane = (d - 1) * wh;
                for px in 0..wh {
                    let l = 2 * n + last_z_plane + px;
                    prev_plane.push(self.sm_hop_link(l, gp * self.em.a[l], 1.0, colour));
                }
                if d > 1 {
                    last_plane.extend_from_slice(prev_plane);
                }
                for z in 0..d {
                    let zm = if z == 0 { d - 1 } else { z - 1 };
                    let zp = if z + 1 == d { 0 } else { z + 1 };
                    let plane = z * wh;
                    let plane_m = zm * wh;
                    let plane_p = zp * wh;
                    for (px, prev_slot) in prev_plane.iter_mut().enumerate().take(wh) {
                        let i = plane + px;
                        let l = 2 * n + i;
                        let fwd = *prev_slot;
                        let cur = if d == 1 {
                            fwd
                        } else if z + 1 == d {
                            last_plane[px]
                        } else {
                            self.sm_hop_link(l, gp * self.em.a[l], 1.0, colour)
                        };
                        hop_cell(i, plane_m + px, plane_p + px, l, &fwd, &cur);
                        *prev_slot = cur;
                    }
                }
            }
        }
    }

    /// Un paso del modelo estándar: saltos con corrientes, Yukawa con el empuje sobre Π y, si los
    /// bosones son dinámicos, los subpasos del Higgs con SU(2)×U(1)_Y y los de SU(3).
    pub(crate) fn sm_step(&mut self) {
        let parity = (self.t & 1) as usize;
        let n = self.n;
        let dim = self.dim;
        let mut psi = std::mem::take(&mut self.sm.psi);
        let mut tmp = std::mem::take(&mut self.sm.tmp);
        let mut z = std::mem::take(&mut self.sm.zcell);
        let mut hop_scratch = std::mem::take(&mut self.sm.hop_scratch);
        let nt = self.sm_nt();
        let dynamic = self.sm.bosons_dynamic;
        let colour = self.sm.quarks && self.sm.colour_dynamic;
        let mut em_e = if dynamic { std::mem::take(&mut self.em.e) } else { Vec::new() };
        let mut ym_e = if dynamic { std::mem::take(&mut self.ym.e) } else { Vec::new() };
        let mut ym3_e = if dynamic && colour { std::mem::take(&mut self.sm.ym3.e) } else { Vec::new() };
        z.resize(nt, cx(0.0, 0.0));
        for s in 0..self.sm.seq[parity].len() {
            let a = self.sm.seq[parity][s];
            let m = self.sm.mat_in[parity][s];
            self.sm_apply_spin(&mut psi, &m);
            if dynamic {
                let mut cur = SmCurrents { em_e: &mut em_e, ym_e: &mut ym_e, ym3_e: &mut ym3_e };
                self.sm_hop_axis(&psi, &mut tmp, a, Some(&mut cur), &mut hop_scratch);
            } else {
                self.sm_hop_axis(&psi, &mut tmp, a, None, &mut hop_scratch);
            }
            if self.sm.zp_active && a == self.sm.zp_axis && self.sm.ng == 3 {
                self.sm_apply_zprime_hop(&mut tmp);
            }
            std::mem::swap(&mut psi, &mut tmp);
        }
        self.sm.hop_scratch = hop_scratch;
        if dynamic {
            self.em.e = em_e;
            self.ym.e = ym_e;
            if colour {
                self.sm.ym3.e = ym3_e;
            }
        }
        let mo = self.sm.mat_out[parity];
        self.sm_apply_spin(&mut psi, &mo);
        // Yukawa con Φ(t) fijo y el empuje exacto sobre Π (omitir integrales de retroacción si los bosones son estáticos)
        let push = self.sm.reaction && dynamic;
        for i in 0..n {
            for (k, zk) in z.iter_mut().enumerate().take(nt) {
                *zk = cx(psi[2 * (i * nt + k)], psi[2 * (i * nt + k) + 1]);
            }
            let phi = [cx(self.higgs.phi[4 * i], self.higgs.phi[4 * i + 1]), cx(self.higgs.phi[4 * i + 2], self.higgs.phi[4 * i + 3])];
            let mut dpi = [cx(0.0, 0.0); 2];
            self.sm_yukawa_cell(&mut z, phi, &mut dpi, push);
            for (k, &zk) in z.iter().enumerate().take(nt) {
                psi[2 * (i * nt + k)] = zk.re;
                psi[2 * (i * nt + k) + 1] = zk.im;
            }
            if push && dynamic {
                for (k, &dk) in dpi.iter().enumerate() {
                    self.higgs.pi[4 * i + 2 * k] += dk.re;
                    self.higgs.pi[4 * i + 2 * k + 1] += dk.im;
                }
            }
        }
        self.sm.psi = psi;
        self.sm.tmp = tmp;
        self.sm.zcell = z;
        if dynamic {
            let s = self.em.substeps.max(1);
            let dt = 1.0 / s as f64;
            for _ in 0..s {
                self.higgs_doublet_substep(dt);
            }
            self.ym.reunitarize_periodic(dim * n);
            if colour {
                std::mem::swap(&mut self.ym, &mut self.sm.ym3);
                self.ym_substeps();
                std::mem::swap(&mut self.ym, &mut self.sm.ym3);
            }
        }
        self.em.invalidate_phases();
        self.t = self.t.wrapping_add(1);
    }

    // ------------------------------------------------------------------ Gauss

    /// Densidades de carga de los fermiones en una celda: (ρ_Y = Σ q_f·|ψ_f|², ρ₂^c, ρ₃^c).
    pub(crate) fn sm_charges_at(&self, i: usize) -> (f64, [f64; 3], [f64; 8]) {
        let nt = self.sm_nt();
        let mut ry = 0.0;
        let mut r2 = [0.0f64; 3];
        let mut r3 = [0.0f64; 8];
        let mut t = [0.0f64; 8];
        let z = &self.sm.psi[2 * i * nt..2 * (i + 1) * nt];
        let at = |k: usize| cx(z[2 * k], z[2 * k + 1]);
        for g in 0..self.sm.ng {
            for (fi, f) in FIELDS.iter().enumerate() {
                if !self.sm.quarks && fi >= 2 {
                    continue;
                }
                let blk = f.ni * f.nc;
                for s in 0..2 {
                    let base = g * NGF + f.off + s * blk;
                    let nrm: f64 = (0..blk).map(|j| at(base + j).norm_sqr()).sum();
                    ry += self.sm.gp * f.y * nrm;
                    if f.ni == 2 {
                        for c in 0..f.nc {
                            self.ym.alg.charge(&[at(base + c), at(base + f.nc + c), cx(0.0, 0.0)], &mut t);
                            for (dst, &tv) in r2.iter_mut().zip(&t) {
                                *dst += tv;
                            }
                        }
                    }
                    if f.nc == 3 {
                        for iso in 0..f.ni {
                            self.sm.ym3.alg.charge(&[at(base + iso * 3), at(base + iso * 3 + 1), at(base + iso * 3 + 2)], &mut t);
                            for (dst, &tv) in r3.iter_mut().zip(&t) {
                                *dst += tv;
                            }
                        }
                    }
                }
            }
        }
        (ry, r2, r3)
    }

    /// G de SU(3) en la celda: cov-div Ẽ₃ − g_s²·ρ₃.
    fn sm_gauss3_at(&self, i: usize, out: &mut [f64]) {
        self.ym_field_covdiv_at(&self.sm.ym3, i, out);
        let (_, _, r3) = self.sm_charges_at(i);
        let gs2 = self.sm.gs * self.sm.gs;
        for (dst, &rv) in out.iter_mut().take(8).zip(&r3) {
            *dst -= gs2 * rv;
        }
    }

    pub(crate) fn sm_store_gauss_ref(&mut self) {
        self.higgs_store_gauss_ref();
        if !(self.sm.quarks && self.sm.colour_dynamic) {
            // sin color dinámico no hay campo de SU(3) (ni ley de Gauss que guardar)
            self.sm.g3_ref = Vec::new();
            return;
        }
        let mut g3 = vec![0.0f64; 8 * self.n];
        let mut tmp = [0.0f64; 8];
        for i in 0..self.n {
            self.sm_gauss3_at(i, &mut tmp);
            g3[8 * i..8 * i + 8].copy_from_slice(&tmp);
        }
        self.sm.g3_ref = g3;
    }

    // ------------------------------------------------------------------ operador en Fourier

    /// Operador de un paso en k (enlaces triviales, Φ uniforme, sin empuje): N × N
    /// con N = 30·ng si `quarks == true`, o N = 6·ng (solo leptones) si `quarks == false`.
    pub(crate) fn sm_step_matrix(&self, parity: usize, k: [f64; 3], phi: [C; 2]) -> Vec<C> {
        let ngf = self.sm_spec_ngf();
        let fields = self.sm_spec_fields();
        let nt = ngf * self.sm.ng;
        let mut m = vec![cx(0.0, 0.0); nt * nt];
        for col in 0..nt {
            let mut z = vec![cx(0.0, 0.0); nt];
            z[col] = cx(1.0, 0.0);
            for (s, &a) in self.sm.seq[parity].iter().enumerate() {
                let mi = self.sm.mat_in[parity][s];
                sm_spin_vec(&mut z, &mi, self.sm.ng, ngf, fields);
                for g in 0..self.sm.ng {
                    for f in fields.iter() {
                        let blk = f.ni * f.nc;
                        for sp in 0..2 {
                            let dir = Self::sm_dir(f, sp);
                            let ph = C::from_polar(1.0, -(dir as f64) * k[a]);
                            for j in 0..blk {
                                z[g * ngf + f.off + sp * blk + j] *= ph;
                            }
                        }
                    }
                }
            }
            let mo = self.sm.mat_out[parity];
            sm_spin_vec(&mut z, &mo, self.sm.ng, ngf, fields);
            let mut dpi = [cx(0.0, 0.0); 2];
            self.sm_yukawa_cell_stride(&mut z, phi, &mut dpi, false, ngf);
            for row in 0..nt {
                m[row * nt + col] = z[row];
            }
        }
        m
    }

    /// Autovalores y autovectores del operador de dos pasos en k (vacío Φ = (0, v)).
    pub(crate) fn sm_two_step_eigen(&self, k: [f64; 3]) -> crate::linalg::Eigen {
        let nt = self.sm_spec_ngf() * self.sm.ng;
        let phi = [cx(0.0, 0.0), cx(self.higgs.v, 0.0)];
        let a = self.sm_step_matrix(0, k, phi);
        let b = self.sm_step_matrix(1, k, phi);
        let mut w = vec![cx(0.0, 0.0); nt * nt];
        for i in 0..nt {
            for j in 0..nt {
                let mut s = cx(0.0, 0.0);
                for l in 0..nt {
                    s += b[i * nt + l] * a[l * nt + j];
                }
                w[i * nt + j] = s;
            }
        }
        eig(w, nt)
    }

    /// |V_CKM| (9) y J de las SVD de Y_u e Y_d: V = W_u†·W_d.
    pub(crate) fn sm_refresh_ckm(&mut self) {
        let ng = self.sm.ng;
        let mut out = vec![0.0f64; 10];
        if ng == 3 {
            let (wu, wd) = (&self.sm.wm[2], &self.sm.wm[1]);
            let mut v = [[cx(0.0, 0.0); 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for g in 0..3 {
                        s += wu[g * 3 + i].conj() * wd[g * 3 + j];
                    }
                    v[i][j] = s;
                    out[3 * i + j] = s.norm();
                }
            }
            out[9] = (v[0][0] * v[1][1] * v[0][1].conj() * v[1][0].conj()).im;
        } else {
            out[0] = 1.0;
        }
        self.sm.ckm = out;
    }

    fn sm_set_sector(&mut self, sec: usize, y: Vec<C>) {
        let ng = self.sm.ng;
        let (sv, w, v) = svd(&y, ng);
        self.sm.ys[sec] = sv;
        self.sm.wm[sec] = w;
        self.sm.vm[sec] = v;
        self.sm.ymat[sec] = y;
    }

    /// Densidad de un multiplete en una celda (invariante gauge), sumada sobre generaciones.
    pub(crate) fn sm_field_density(&self, i: usize, fi: usize) -> f64 {
        let f = FIELDS[fi];
        let nt = self.sm_nt();
        let blk = 2 * f.ni * f.nc;
        let mut e = 0.0;
        for g in 0..self.sm.ng {
            let k0 = i * nt + g * NGF + f.off;
            for k in k0..k0 + blk {
                e += self.sm.psi[2 * k].powi(2) + self.sm.psi[2 * k + 1].powi(2);
            }
        }
        e
    }

    /// Densidad de una componente (especie) en una celda, sumada sobre generaciones, espín y color.
    pub(crate) fn sm_species_density(&self, i: usize, sp: usize) -> f64 {
        let (fi, iso) = SPECIES[sp.min(6)];
        let f = FIELDS[fi];
        let nt = self.sm_nt();
        let mut e = 0.0;
        for g in 0..self.sm.ng {
            for s in 0..2 {
                for c in 0..f.nc {
                    let k = i * nt + g * NGF + f.off + s * f.ni * f.nc + iso * f.nc + c;
                    e += self.sm.psi[2 * k].powi(2) + self.sm.psi[2 * k + 1].powi(2);
                }
            }
        }
        e
    }
    /// Extrae de los autoestados del operador de dos pasos en k = 0 una base ortonormal unitaria de
    /// 3 generaciones para `u_L` (`iso = 0`) y `d_L` (`iso = 1`), agrupando subespacios degenerados
    /// mediante ortonormalización DGKS (`linalg::orthonormalize_columns` + `complete_complex_isometry`).
    fn sm_walk_left_bases(&self) -> ([[C; 3]; 3], [[C; 3]; 3]) {
        let e = self.sm_two_step_eigen([0.0; 3]);
        let comp = |g: usize, iso: usize, s: usize, c: usize| g * NGF + FIELDS[2].off + s * 6 + iso * 3 + c;
        let extract_basis = |iso: usize, ys: &[f64]| -> [[C; 3]; 3] {
            let targets: [f64; 3] = [ys[0] * self.higgs.v, ys[1] * self.higgs.v, ys[2] * self.higgs.v];
            let mut basis: Vec<Vec<C>> = Vec::with_capacity(3);
            let mut i = 0usize;
            while i < 3 {
                let mut end = i + 1;
                while end < 3 && (targets[end] - targets[i]).abs() <= 1e-5 {
                    end += 1;
                }
                let mult = end - i;
                let tgt = targets[i];
                let tgt_lam = C::from_polar(1.0, -2.0 * tgt);
                let mut cands: Vec<(f64, Vec<C>)> = Vec::new();
                for (k, &lam) in e.values.iter().enumerate() {
                    if (lam - tgt_lam).norm() > 2e-5 {
                        continue;
                    }
                    for s in 0..2 {
                        for c in 0..3 {
                            let v = vec![
                                e.vectors[k][comp(0, iso, s, c)],
                                e.vectors[k][comp(1, iso, s, c)],
                                e.vectors[k][comp(2, iso, s, c)],
                            ];
                            let n2: f64 = v.iter().map(|z| z.norm_sqr()).sum();
                            if n2 > 1e-16 {
                                cands.push((n2, v));
                            }
                        }
                    }
                }
                cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut proj: Vec<Vec<C>> = Vec::with_capacity(cands.len());
                for (_, mut v) in cands {
                    for _ in 0..2 {
                        for prev in &basis {
                            let dot: C = prev.iter().zip(&v).map(|(p, c)| p.conj() * c).sum();
                            for (c, &p) in v.iter_mut().zip(prev) {
                                *c -= dot * p;
                            }
                        }
                    }
                    proj.push(v);
                }
                let ortho = orthonormalize_columns(&proj, 1e-8);
                for v in ortho.into_iter().take(mult) {
                    basis.push(v);
                }
                i = end;
            }
            let rank = basis.len().min(3);
            let mut u = vec![cx(0.0, 0.0); 9];
            for (col, v) in basis.iter().enumerate().take(rank) {
                for (row, &vr) in v.iter().enumerate().take(3) {
                    u[row * 3 + col] = vr;
                }
            }
            if rank < 3 {
                complete_complex_isometry(&mut u, 3, 3, rank);
            }
            let mut out = [[cx(0.0, 0.0); 3]; 3];
            for (col, slot) in out.iter_mut().enumerate() {
                for (row, dst) in slot.iter_mut().enumerate() {
                    *dst = u[row * 3 + col];
                }
            }
            out
        };
        (extract_basis(0, &self.sm.ys[2]), extract_basis(1, &self.sm.ys[1]))
    }
}

/// Aplica una matriz de espín 2×2 a todas las parejas activas de un vector de amplitudes de una celda.
fn sm_spin_vec(z: &mut [C], m: &M2, ng: usize, ngf: usize, fields: &[FieldDef]) {
    for g in 0..ng {
        for f in fields.iter() {
            let blk = f.ni * f.nc;
            for j in 0..blk {
                let (p0, p1) = (g * ngf + f.off + j, g * ngf + f.off + blk + j);
                let [na, nb] = m2_apply(m, [z[p0], z[p1]]);
                z[p0] = na;
                z[p1] = nb;
            }
        }
    }
}

/// Matriz unitaria aleatoria (ortonormalización DGKS de columnas gaussianas complejas vía `crate::linalg`).
pub fn random_unitary(n: usize, rng: &mut SplitMix64) -> Vec<C> {
    if n == 0 {
        return Vec::new();
    }
    let cols: Vec<Vec<C>> = (0..n).map(|_| (0..n).map(|_| cx(rng.gauss(), rng.gauss())).collect()).collect();
    let ortho = orthonormalize_columns(&cols, 1e-12);
    let rank = ortho.len().min(n);
    let mut u = vec![cx(0.0, 0.0); n * n];
    for (col, v) in ortho.iter().enumerate().take(rank) {
        for (r, &vr) in v.iter().enumerate() {
            u[r * n + col] = vr;
        }
    }
    if rank < n {
        complete_complex_isometry(&mut u, n, n, rank);
    }
    u
}

/// Autovector de helicidad de `σ · k̂` con autovalor `+1` (quiralidad R) o `−1` (L); espín arriba si `k = 0`.
fn sm_helicity_spinor(k: [f64; 3], right: bool) -> [C; 2] {
    let kn = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
    if kn < 1e-12 {
        return [cx(1.0, 0.0), cx(0.0, 0.0)];
    }
    let (th, ph) = ((k[2] / kn).clamp(-1.0, 1.0).acos(), k[1].atan2(k[0]));
    if right {
        [cx((0.5 * th).cos(), 0.0), C::from_polar((0.5 * th).sin(), ph)]
    } else {
        [cx(-(0.5 * th).sin(), 0.0), C::from_polar((0.5 * th).cos(), ph)]
    }
}

impl QuantumSpacetimeUniverse {
    /// Envolvente gaussiana normalizada a `self.packet_norm` centrada en `(x, y, z)` con portadora `k`.
    fn sm_gaussian_packet_amps(&self, pos: [f64; 3], sigma: f64, k: [f64; 3]) -> (Vec<C>, f64) {
        let (w, h, d) = (self.w as f64, self.h as f64, self.d as f64);
        let s = sigma.max(0.5);
        let inv_2s2 = 1.0 / (2.0 * s * s);
        let mut amps = vec![cx(0.0, 0.0); self.n];
        let mut norm = 0.0;
        for (i, amp) in amps.iter_mut().enumerate().take(self.n) {
            let (px, py, pz) = self.coords(i);
            let (dx, dy, dz) = (min_image(px as f64 - pos[0], w), min_image(py as f64 - pos[1], h), min_image(pz as f64 - pos[2], d));
            let arg = (dx * dx + dy * dy + dz * dz) * inv_2s2;
            if arg > 40.0 {
                continue;
            }
            *amp = C::from_polar((-arg).exp(), k[0] * dx + k[1] * dy + k[2] * dz);
            norm += amp.norm_sqr();
        }
        let sc = self.packet_norm.sqrt() / norm.max(1e-300).sqrt();
        (amps, sc)
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.21 (escenario 6): 1 o 3 generaciones (L, e_R y, con `quarks`, Q_L, u_R y d_R) más el doblete
    /// de Higgs, con SU(3) (dinámico si `colour_dynamic`), SU(2) con g y U(1)_Y con g′. Valores por
    /// defecto de §3.19: λ = 0,02, v = 1, κ = 0,25, s = 2 y Yukawas 0,4, 0,3 y 0,5. 3D.
    pub fn set_scenario_sm(&mut self, generations: u32, quarks: bool, colour_dynamic: bool, g: f32, g_prime: f32, g_s: f32) {
        self.message.clear();
        if self.dim != 3 {
            self.set_message("El escenario del modelo estándar es 3D.");
            return;
        }
        if generations >= 3 && self.n > 24 * 24 * 24 {
            self.set_message("Con tres generaciones la malla está limitada a 24³ (§2.22).");
            return;
        }
        #[cfg(target_arch = "wasm32")]
        if self.n > 65_536 {
            self.set_message("En WebAssembly el modelo estándar está limitado a 65 536 celdas para evitar agotar memoria.");
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.n > 64 * 64 * 64 {
            self.set_message("El modelo estándar de 1 generación está limitado a 64³ celdas.");
            return;
        }
        let g = crate::util::clamp_finite(g as f64, -10.0, 10.0, 0.6);
        let g_prime = crate::util::clamp_finite(g_prime as f64, -10.0, 10.0, 0.4);
        let g_s = crate::util::clamp_finite(g_s as f64, -10.0, 10.0, 0.8);
        let n = self.n;
        let ng = if generations >= 3 { 3 } else { 1 };
        let f64_sz = std::mem::size_of::<f64>();
        let est_sm = (|| -> Option<usize> {
            let ferm = 4usize.checked_mul(NGF)?.checked_mul(ng)?.checked_mul(n)?.checked_mul(f64_sz)?;
            let links = self.dim.checked_mul(n)?;
            let ym2 = links.checked_mul(2 * 4 + 3 + 3)?.checked_mul(f64_sz)?;
            let ym3 = if quarks && colour_dynamic {
                links.checked_mul(2 * 9 + 8 + 8)?.checked_mul(f64_sz)?
            } else {
                0
            };
            let higgs = self.estimate_higgs_bytes(4)?;
            let em = links.checked_mul(6)?.checked_add(n.checked_mul(2)?)?.checked_mul(f64_sz)?;
            let hop_sz = std::mem::size_of::<HopLink>();
            let scratch_elems = 2usize
                .checked_mul(self.w)?
                .checked_add(if self.dim == 3 {
                    self.w.checked_mul(self.h)?.checked_mul(if self.d > 1 { 2 } else { 1 })?
                } else {
                    0
                })?;
            let hop_scratch = scratch_elems.checked_mul(hop_sz)?;
            ferm.checked_add(ym2)?
                .checked_add(ym3)?
                .checked_add(higgs)?
                .checked_add(em)?
                .checked_add(hop_scratch)
        })();
        if !self.check_mode_budget(est_sm, "el Modelo Estándar") {
            return;
        }
        let Some(psi_len) = n.checked_mul(2 * NGF).and_then(|v| v.checked_mul(ng)) else {
            self.set_message("Dimensiones del Modelo Estándar fuera de rango.");
            return;
        };
        // Reservar todos los búferes pesados de forma falible ANTES de desmontar el escenario activo
        // para garantizar atomicidad y sincronización de `ActiveEngine` ante OOM.
        let ym3_cells = if quarks && colour_dynamic { n } else { 0 };
        let (Some(psi), Some(tmp), Some(ym3), Some(ym2)) = (
            crate::util::try_alloc_vec(psi_len, 0.0f64),
            crate::util::try_alloc_vec(psi_len, 0.0f64),
            YmField::try_new_minimal(3, self.dim, ym3_cells),
            YmField::try_new_minimal(2, self.dim, n),
        ) else {
            self.set_message("Memoria insuficiente para los campos del Modelo Estándar.");
            return;
        };
        if self.scenario != 6 {
            // los ajustes comunes del escenario sin asignar el SM por defecto dos veces
            self.set_scenario_core(6, false);
        }
        self.scenario = 6;
        self.nc = 2;
        let mut sm = Sm::new();
        sm.ng = ng;
        sm.quarks = quarks;
        sm.colour_dynamic = colour_dynamic;
        sm.g = g;
        sm.gp = g_prime;
        sm.gs = g_s;
        sm.psi = psi;
        sm.tmp = tmp;
        // el campo de SU(3) solo se reserva con color dinámico y en forma mínima (sin búferes duplicados)
        sm.ym3 = ym3;
        sm.active = true;
        sm.rebuild();
        self.sm = sm;
        // bosones: el doblete de §2.12 sobre SU(2) (ym, reserva mínima) y U(1)_Y (em)
        self.ncol = 1;
        self.ym = ym2;
        self.em = crate::em::EmField::new(self.w, self.h, self.d);
        if !self.ensure_em_buffers() {
            self.scenario = 0;
            self.nc = self.nc_max;
            self.sm = Sm::new();
            self.ym = YmField::new(1, self.dim, 0);
            self.em = crate::em::EmField::new(self.w, self.h, self.d);
            self.higgs = crate::higgs::HiggsField::new();
            self.sync_engine();
            return;
        }
        self.em.mode = 2;
        self.em.kappa = 0.25;
        self.higgs.g = g;
        self.higgs.gp = g_prime;
        self.em.q = 0.5 * g_prime;
        self.em.invalidate_phases();
        self.higgs.v = 1.0;
        self.higgs.lambda = 0.02;
        self.higgs.mode = 2;
        // Asegura estabilidad CFL para cualquier (g, g') ∈ [-10, 10] manteniendo s = 2 y κ = 0.25
        // en todo el régimen estándar (g² + g'² ≤ 97.6) y subiendo `substeps` si el acoplamiento es extremo.
        let mass_coeff = 0.125 * (g * g + g_prime * g_prime) * self.higgs.v * self.higgs.v;
        let req_s2 = (self.em.kappa * (self.dim as f64 + mass_coeff)) / 0.95;
        self.em.substeps = req_s2.sqrt().ceil().clamp(2.0, 16.0) as u32;
        self.higgs_enforce_cfl();
        if !self.higgs_alloc(4) {
            self.scenario = 0;
            self.nc = self.nc_max;
            self.sm = Sm::new();
            self.ym = YmField::new(1, self.dim, 0);
            self.em = crate::em::EmField::new(self.w, self.h, self.d);
            self.higgs = crate::higgs::HiggsField::new();
            self.sync_engine();
            return;
        }
        for i in 0..n {
            self.higgs.phi[4 * i + 2] = 1.0;
        }
        let yv = [0.4, 0.3, 0.5];
        for (sec, &yv_s) in yv.iter().enumerate() {
            let mut y = vec![cx(0.0, 0.0); ng * ng];
            for k in 0..ng {
                y[k * ng + k] = cx(yv_s, 0.0);
            }
            self.sm_set_sector(sec, y);
        }
        self.sm_refresh_ckm();
        self.t = 0;
        self.render_mode = 0;
        self.sm_store_gauss_ref();
        self.sync_engine();
    }

    /// Yukawas (masas y·v en el vacío): en cada generación los mismos (0 = sin masa).
    pub fn set_yukawa_sm(&mut self, y_e: f32, y_d: f32, y_u: f32) {
        if !self.sm.active || !(y_e.is_finite() && y_d.is_finite() && y_u.is_finite()) {
            return;
        }
        let ng = self.sm.ng;
        for (sec, yv) in [y_e, y_d, y_u].into_iter().enumerate() {
            let yv = (yv as f64).clamp(-10.0, 10.0);
            let mut y = vec![cx(0.0, 0.0); ng * ng];
            for k in 0..ng {
                y[k * ng + k] = cx(yv, 0.0);
            }
            self.sm_set_sector(sec, y);
        }
        self.sm_refresh_ckm();
        self.sm_refresh_zprime();
    }

    /// §2.22: tres generaciones con matrices de Yukawa complejas 3×3 (18 f32: re, im por filas). Se
    /// guarda su SVD para el paso. Valida los tres sectores por adelantado para evitar actualizaciones parciales.
    pub fn set_yukawa_matrices_sm(&mut self, y_e: &[f32], y_d: &[f32], y_u: &[f32]) {
        self.message.clear();
        if !self.sm.active || self.sm.ng != 3 {
            self.set_message("Las matrices de Yukawa necesitan el escenario 6 con tres generaciones.");
            return;
        }
        let sectors = [y_e, y_d, y_u];
        if sectors.iter().any(|ym| ym.len() < 18 || !ym[..18].iter().all(|v| v.is_finite())) {
            self.set_message("Las matrices de Yukawa deben tener 18 f32 finitos por sector (e, d, u).");
            return;
        }
        for (sec, ym) in sectors.into_iter().enumerate() {
            let y: Vec<C> = (0..9).map(|k| cx(ym[2 * k] as f64, ym[2 * k + 1] as f64)).collect();
            self.sm_set_sector(sec, y);
        }
        self.sm_refresh_ckm();
        self.sm_refresh_zprime();
    }

    /// Matrices de Yukawa aleatorias W·diag(y)·V† con W y V unitarias de la semilla dada y los valores
    /// singulares de §3.20 (e: 0,05, 0,21, 0,43; d: 0,08, 0,17, 0,37; u: 0,11, 0,26, 0,52). Con `real`,
    /// W y V reales (ortogonales): sin fase, J = 0. Devuelve las 54 f32 (e, d, u).
    pub fn random_yukawa_matrices(&self, seed: u32, real: bool) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed as u64 ^ 0x5EED);
        let svs = [[0.05, 0.21, 0.43], [0.08, 0.17, 0.37], [0.11, 0.26, 0.52]];
        let mut out = Vec::with_capacity(54);
        for sv in svs.iter() {
            let mut w = random_unitary(3, &mut rng);
            let mut v = random_unitary(3, &mut rng);
            if real {
                for m in [&mut w, &mut v] {
                    let cols: Vec<Vec<C>> = (0..3).map(|col| (0..3).map(|r| cx(m[r * 3 + col].re, 0.0)).collect()).collect();
                    let ortho = orthonormalize_columns(&cols, 1e-12);
                    let rank = ortho.len().min(3);
                    let mut q = vec![cx(0.0, 0.0); 9];
                    for (col, vec_c) in ortho.iter().enumerate().take(rank) {
                        for (r, &zr) in vec_c.iter().enumerate() {
                            q[r * 3 + col] = zr;
                        }
                    }
                    if rank < 3 {
                        complete_complex_isometry(&mut q, 3, 3, rank);
                    }
                    *m = q;
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for (k, &svk) in sv.iter().enumerate() {
                        s += w[i * 3 + k] * svk * v[j * 3 + k].conj();
                    }
                    out.push(s.re as f32);
                    out.push(s.im as f32);
                }
            }
        }
        out
    }
}

impl QuantumSpacetimeUniverse {
    /// |V| (9 valores, fila mayor) y J, de las SVD de Y_u e Y_d.
    pub fn ckm_ptr(&self) -> *const f64 {
        crate::util::slice_ptr_or_null(&self.sm.ckm)
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    pub fn ckm(&self) -> Vec<f64> {
        self.sm.ckm.clone()
    }

    /// [Im det[Y_u·Y_u†, Y_d·Y_d†], 2·J·Π(Δm²_u)·Π(Δm²_d), Re det (0), J sacado del conmutador
    /// = Im det/(2·Π(Δm²_u)·Π(Δm²_d))].
    pub fn jarlskog_check(&self) -> Vec<f64> {
        if self.sm.ng != 3 {
            return vec![0.0; 4];
        }
        let hm = |y: &[C]| -> Mat {
            let mut m = Mat::zero(3);
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for k in 0..3 {
                        s += y[i * 3 + k] * y[j * 3 + k].conj();
                    }
                    m.set(i, j, s);
                }
            }
            m
        };
        let (a, b) = (hm(&self.sm.ymat[2]), hm(&self.sm.ymat[1]));
        let comm = a.mul(&b).add(&b.mul(&a).scale(cx(-1.0, 0.0)));
        let det = comm.det();
        let pd = |s: &[f64]| (s[2] * s[2] - s[1] * s[1]) * (s[2] * s[2] - s[0] * s[0]) * (s[1] * s[1] - s[0] * s[0]);
        let pp = pd(&self.sm.ys[2]) * pd(&self.sm.ys[1]);
        let j_est = if pp.abs() > 1e-30 { det.im / (2.0 * pp) } else { 0.0 };
        vec![det.im, 2.0 * self.sm.ckm[9] * pp, det.re, j_est]
    }

    /// Autoestados del operador de dos pasos en k (vacío Φ = (0, v), enlaces triviales): por cada uno,
    /// [ε, peso en ν_L, en e (L + R), en u (L + R), en d (L + R)], ordenados por ε.
    pub fn sm_spectrum_weights(&self, kx: f32, ky: f32, kz: f32) -> Vec<f64> {
        if !self.sm.active || !(kx.is_finite() && ky.is_finite() && kz.is_finite()) {
            return Vec::new();
        }
        let e = self.sm_two_step_eigen([kx as f64, ky as f64, kz as f64]);
        let ngf = self.sm_spec_ngf();
        let fields = self.sm_spec_fields();
        // especie de cada amplitud de la celda: 0 = ν, 1 = e, 2 = u, 3 = d
        let mut kind = vec![0usize; ngf * self.sm.ng];
        for g in 0..self.sm.ng {
            for (fi, f) in fields.iter().enumerate() {
                for s in 0..2 {
                    for iso in 0..f.ni {
                        for c in 0..f.nc {
                            let k = match (fi, iso) {
                                (0, 0) => 0,
                                (0, _) | (1, _) => 1,
                                (2, 0) | (3, _) => 2,
                                _ => 3,
                            };
                            kind[g * ngf + f.off + s * f.ni * f.nc + iso * f.nc + c] = k;
                        }
                    }
                }
            }
        }
        let mut rows: Vec<[f64; 5]> = e
            .values
            .iter()
            .zip(&e.vectors)
            .map(|(l, v)| {
                let mut w = [0.0f64; 4];
                for (k, z) in v.iter().enumerate() {
                    w[kind[k]] += z.norm_sqr();
                }
                let tot: f64 = w.iter().sum::<f64>().max(1e-300);
                [-l.arg() / 2.0, w[0] / tot, w[1] / tot, w[2] / tot, w[3] / tot]
            })
            .collect();
        rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
        rows.concat()
    }

    /// §2.21: paquete gaussiano de una especie (0 = ν_L, 1 = e_L, 2 = e_R, 3 = u_L, 4 = d_L, 5 = u_R,
    /// 6 = d_R; color para los quarks; primera generación; norma de `set_packet_norm`), con el espinor de la helicidad que le
    /// corresponde a su quiralidad en la dirección de k (−1 para L, +1 para R; espín arriba con k = 0).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_sm_packet(&mut self, species: u32, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, colour: u32) {
        if !self.sm.active || ![x, y, z, sigma, kx, ky, kz].iter().all(|v| v.is_finite()) {
            return;
        }
        let sp = (species as usize).min(6);
        let (fi, iso) = SPECIES[sp];
        if !self.sm.quarks && fi >= 2 {
            return;
        }
        let f = FIELDS[fi];
        let col = if f.nc == 3 { (colour as usize).min(2) } else { 0 };
        let k = [kx as f64, ky as f64, kz as f64];
        let spinor = sm_helicity_spinor(k, f.right);
        let nt = self.sm_nt();
        let (amps, sc) = self.sm_gaussian_packet_amps([x as f64, y as f64, z as f64], sigma as f64, k);
        for (i, &amp) in amps.iter().enumerate().take(self.n) {
            if amp.norm_sqr() == 0.0 {
                continue;
            }
            for (sidx, &sp_val) in spinor.iter().enumerate() {
                let kk = i * nt + f.off + sidx * f.ni * f.nc + iso * f.nc + col;
                let v = amp * sp_val * sc;
                self.sm.psi[2 * kk] += v.re;
                self.sm.psi[2 * kk + 1] += v.im;
            }
        }
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Fermiones aleatorios: amplitud gaussiana `amp` en todas las componentes activas (campos fuertes
    /// para las pruebas de Gauss).
    pub fn seed_sm_random(&mut self, amp: f32, seed: u32) {
        if !self.sm.active || !amp.is_finite() {
            return;
        }
        let amp = (amp as f64).clamp(-1e3, 1e3);
        let mut rng = SplitMix64::new(seed as u64 ^ 0x5EED5);
        let nt = self.sm_nt();
        for i in 0..self.n {
            for g in 0..self.sm.ng {
                for (fi, f) in FIELDS.iter().enumerate() {
                    if !self.sm.quarks && fi >= 2 {
                        continue;
                    }
                    for j in 0..2 * f.ni * f.nc {
                        let k = i * nt + g * NGF + f.off + j;
                        self.sm.psi[2 * k] += amp * rng.gauss();
                        self.sm.psi[2 * k + 1] += amp * rng.gauss();
                    }
                }
            }
        }
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Norma de una especie (conversiones ν_L ↔ e_L y e_L ↔ e_R).
    pub fn species_norm(&self, species: u32) -> f64 {
        if !self.sm.active {
            return 0.0;
        }
        (0..self.n).map(|i| self.sm_species_density(i, species as usize)).sum()
    }

    /// Centroide (media circular) de una especie en el eje.
    pub fn species_centroid(&self, species: u32, axis: u32) -> f64 {
        if !self.sm.active {
            return f64::NAN;
        }
        let a = (axis as usize).min(2);
        let l_len = [self.w, self.h, self.d][a];
        if l_len == 0 {
            return f64::NAN;
        }
        let mut marg = vec![0.0f64; l_len];
        for i in 0..self.n {
            let e = self.sm_species_density(i, species as usize);
            if e == 0.0 {
                continue;
            }
            let (x, y, z) = self.coords(i);
            marg[[x, y, z][a]] += e;
        }
        crate::util::circular_mean_marginal(&marg)
    }

    /// Residuos de Gauss [SU(3), SU(2), U(1)_Y] respecto de la referencia guardada.
    pub fn sm_gauss_residuals(&self) -> Vec<f64> {
        if !self.sm.active {
            return vec![0.0; 3];
        }
        if !self.sm.bosons_dynamic {
            // con los bosones fijos (campos externos) no hay ley de Gauss que conservar
            return vec![f64::NAN; 3];
        }
        let r = self.higgs_gauss_residual_parts();
        if !(self.sm.quarks && self.sm.colour_dynamic) || self.sm.g3_ref.len() < 8 * self.n {
            // sin color dinámico, Ẽ₃ no responde a las corrientes: la ley de Gauss de SU(3) no aplica
            return vec![f64::NAN, r[0], r[1]];
        }
        let mut g3 = 0.0f64;
        let mut tmp = [0.0f64; 8];
        for i in 0..self.n {
            self.sm_gauss3_at(i, &mut tmp);
            for (c, &tc) in tmp.iter().enumerate() {
                g3 = crate::util::max_propagating_nan(g3, (tc - self.sm.g3_ref[8 * i + c]).abs());
            }
        }
        vec![g3, r[0], r[1]]
    }

    /// Guarda la ley de Gauss actual como referencia (tras sembrar el estado).
    pub fn sm_store_gauss_reference(&mut self) {
        if self.sm.active {
            self.sm_store_gauss_ref();
        }
    }

    /// Masas en el vacío (y·v) por sector: [e…, d…, u…], ng valores cada uno, en orden creciente.
    pub fn sm_masses(&self) -> Vec<f64> {
        let v = self.higgs.v;
        self.sm.ys.iter().flat_map(|ys| ys.iter().map(move |y| y * v)).collect()
    }

    /// Bosones dinámicos (por defecto) o fijos (enlaces y Higgs externos).
    pub fn set_sm_bosons_dynamic(&mut self, on: bool) {
        let was = self.sm.bosons_dynamic;
        self.sm.bosons_dynamic = on;
        if self.sm.active && on && !was {
            self.sm_store_gauss_ref();
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// El empuje del Yukawa sobre Π (imprescindible para la ley de Gauss; se puede quitar para
    /// comprobarlo).
    pub fn set_sm_higgs_reaction(&mut self, on: bool) {
        self.sm.reaction = on;
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Campo externo uniforme en los enlaces de un eje: U₂ = exp(−i·angle·T^gen) y A_Y = ay.
    pub fn set_sm_link_field(&mut self, axis: u32, generator: u32, angle: f32, ay: f32) {
        if !self.sm.active || !(angle.is_finite() && ay.is_finite()) {
            return;
        }
        let a = (axis as usize).min(self.dim - 1);
        let mut th = [0.0f64; 3];
        th[(generator as usize).clamp(1, 3) - 1] = (angle as f64).clamp(-1e6, 1e6);
        let ay = (ay as f64).clamp(-1e6, 1e6);
        let u = self.ym.alg.exp_minus_i(&th);
        for i in 0..self.n {
            self.ym.set_link(a * self.n + i, &u);
            self.em.a[a * self.n + i] = ay;
        }
        self.em.invalidate_phases();
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Añade ruido al Higgs (Φ y Π) para las pruebas de Gauss.
    pub fn perturb_sm_higgs(&mut self, amp: f32, seed: u32) {
        if !self.sm.active || !amp.is_finite() {
            return;
        }
        let amp = (amp as f64).clamp(-1e3, 1e3);
        let mut rng = SplitMix64::new(seed as u64 ^ 0x4846);
        for v in self.higgs.phi.iter_mut() {
            *v += amp * rng.gauss();
        }
        for v in self.higgs.pi.iter_mut() {
            *v += amp * rng.gauss();
        }
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Transformación gauge aleatoria de SU(3)×SU(2)×U(1)_Y (amplitud dada) sobre fermiones, Higgs,
    /// enlaces y campos eléctricos, con las referencias de Gauss. Nada físico debe cambiar.
    pub fn sm_random_gauge(&mut self, amplitude: f32, seed: u32) {
        if !self.sm.active || !amplitude.is_finite() {
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let amp = amplitude as f64;
        // con el color fijo, los enlaces de SU(3) son la identidad y el salto no los lee: no se giran
        let colour = self.sm.quarks && self.sm.colour_dynamic;
        let mat_sz = std::mem::size_of::<Mat>();
        let est_bytes = n.checked_mul(
            mat_sz
                .saturating_mul(if colour { 2 } else { 1 })
                .saturating_add(std::mem::size_of::<f64>()),
        );
        if !self.check_mode_budget(est_bytes, "la transformación gauge del Modelo Estándar") {
            return;
        }
        let Some(mut o2) = crate::util::try_alloc_vec(n, Mat::identity(2)) else {
            self.set_message("Memoria insuficiente para la transformación gauge del Modelo Estándar.");
            return;
        };
        let mut o3 = if colour {
            let Some(v) = crate::util::try_alloc_vec(n, Mat::identity(3)) else {
                self.set_message("Memoria insuficiente para la transformación gauge SU(3) del Modelo Estándar.");
                return;
            };
            v
        } else {
            Vec::new()
        };
        let Some(mut chi) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para las fases U(1) del Modelo Estándar.");
            return;
        };
        let mut rng = SplitMix64::new(seed as u64 ^ 0x6A06E5);
        for slot in &mut o2 {
            *slot = self.ym.alg.exp_minus_i(&[amp * rng.gauss(), amp * rng.gauss(), amp * rng.gauss()]);
        }
        if colour {
            for slot in &mut o3 {
                let mut th = [0.0f64; 8];
                for v in &mut th {
                    *v = amp * rng.gauss();
                }
                *slot = self.sm.ym3.alg.exp_minus_i(&th);
            }
        }
        for slot in &mut chi {
            *slot = amp * rng.gauss();
        }
        let gp = self.sm.gp;
        let nt = self.sm_nt();
        let n_fields = if self.sm.quarks { FIELDS.len() } else { 2 };
        // fermiones (omite sectores de quarks vacíos cuando `quarks == false`)
        for i in 0..n {
            for g in 0..self.sm.ng {
                for f in &FIELDS[..n_fields] {
                    let blk = f.ni * f.nc;
                    let ph = C::from_polar(1.0, gp * f.y * chi[i]);
                    for s in 0..2 {
                        let base = i * nt + g * NGF + f.off + s * blk;
                        let mut v = [cx(0.0, 0.0); 6];
                        for (j, vj) in v.iter_mut().enumerate().take(blk) {
                            *vj = cx(self.sm.psi[2 * (base + j)], self.sm.psi[2 * (base + j) + 1]) * ph;
                        }
                        if f.ni == 2 {
                            for c in 0..f.nc {
                                let r = o2[i].apply(&[v[c], v[f.nc + c], cx(0.0, 0.0)]);
                                v[c] = r[0];
                                v[f.nc + c] = r[1];
                            }
                        }
                        if colour && f.nc == 3 {
                            for iso in 0..f.ni {
                                let r = o3[i].apply(&[v[iso * 3], v[iso * 3 + 1], v[iso * 3 + 2]]);
                                v[iso * 3..iso * 3 + 3].copy_from_slice(&r);
                            }
                        }
                        for (j, &vj) in v.iter().enumerate().take(blk) {
                            self.sm.psi[2 * (base + j)] = vj.re;
                            self.sm.psi[2 * (base + j) + 1] = vj.im;
                        }
                    }
                }
            }
        }
        // Higgs (Y = ½)
        let rot_higgs = |fld: &mut [f64]| {
            for (i, (&om, &ch)) in o2.iter().zip(&chi).enumerate() {
                let ph = C::from_polar(1.0, 0.5 * gp * ch);
                let v = [cx(fld[4 * i], fld[4 * i + 1]) * ph, cx(fld[4 * i + 2], fld[4 * i + 3]) * ph, cx(0.0, 0.0)];
                let r = om.apply(&v);
                fld[4 * i] = r[0].re;
                fld[4 * i + 1] = r[0].im;
                fld[4 * i + 2] = r[1].re;
                fld[4 * i + 3] = r[1].im;
            }
        };
        if self.higgs.phi.len() >= 4 * n && self.higgs.pi.len() >= 4 * n {
            rot_higgs(&mut self.higgs.phi);
            rot_higgs(&mut self.higgs.pi);
            if self.higgs.has_pins && self.higgs.pin_val.len() >= 4 * n {
                rot_higgs(&mut self.higgs.pin_val);
            }
        }
        // enlaces y campos
        let mut tmp = [0.0f64; 8];
        for a in 0..dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                let l = a * n + i;
                let u = o2[ip].mul(&self.ym.link(l)).mul_dag(&o2[i]);
                self.ym.set_link(l, &u);
                let x = self.ym.alg.combine(&self.ym.e[l * 3..l * 3 + 3]);
                let ad = o2[i].mul(&x).mul_dag(&o2[i]);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.e[l * 3..l * 3 + 3].copy_from_slice(&tmp[..3]);
                if colour {
                    let u3 = o3[ip].mul(&self.sm.ym3.link(l)).mul_dag(&o3[i]);
                    self.sm.ym3.set_link(l, &u3);
                    let x3 = self.sm.ym3.alg.combine(&self.sm.ym3.e[l * 8..l * 8 + 8]);
                    let ad3 = o3[i].mul(&x3).mul_dag(&o3[i]);
                    self.sm.ym3.alg.components(&ad3, &mut tmp);
                    self.sm.ym3.e[l * 8..l * 8 + 8].copy_from_slice(&tmp[..8]);
                }
                self.em.a[l] += chi[ip] - chi[i];
            }
        }
        // referencias de Gauss
        let has_gref = self.higgs.g_ref.len() >= 4 * n;
        let has_g3ref = colour && self.sm.g3_ref.len() >= 8 * n;
        for i in 0..n {
            if has_gref {
                let x = self.ym.alg.combine(&self.higgs.g_ref[4 * i..4 * i + 3]);
                let ad = o2[i].mul(&x).mul_dag(&o2[i]);
                self.ym.alg.components(&ad, &mut tmp);
                self.higgs.g_ref[4 * i..4 * i + 3].copy_from_slice(&tmp[..3]);
            }
            if has_g3ref {
                let x3 = self.sm.ym3.alg.combine(&self.sm.g3_ref[8 * i..8 * i + 8]);
                let ad3 = o3[i].mul(&x3).mul_dag(&o3[i]);
                self.sm.ym3.alg.components(&ad3, &mut tmp);
                self.sm.g3_ref[8 * i..8 * i + 8].copy_from_slice(&tmp[..8]);
            }
        }
        self.em.invalidate_phases();
    }

    /// Distancia máxima entre las densidades invariantes gauge (la de cada multiplete: L, e_R, Q_L, u_R
    /// y d_R, sumadas sobre isospín, color y espín) de dos universos. ν_L y e_L por separado no son
    /// invariantes: una transformación de SU(2) los mezcla.
    pub fn sm_density_distance(&self, other: &QuantumSpacetimeUniverse) -> f64 {
        if !self.sm.active || !other.sm.active || other.n != self.n || other.sm.ng != self.sm.ng {
            return f64::NAN;
        }
        let mut d = 0.0f64;
        for i in 0..self.n {
            for fi in 0..5 {
                d = crate::util::max_propagating_nan(d, (self.sm_field_density(i, fi) - other.sm_field_density(i, fi)).abs());
            }
        }
        d
    }

    /// Cuasi-energías por paso del operador de dos pasos en k (vacío Φ = (0, v), enlaces triviales):
    /// −arg(λ)/2 ordenadas.
    pub fn sm_spectrum(&self, kx: f32, ky: f32, kz: f32) -> Vec<f64> {
        if !self.sm.active || !(kx.is_finite() && ky.is_finite() && kz.is_finite()) {
            return Vec::new();
        }
        let e = self.sm_two_step_eigen([kx as f64, ky as f64, kz as f64]);
        let mut v: Vec<f64> = e.values.iter().map(|l| -l.arg() / 2.0).collect();
        v.sort_by(f64::total_cmp);
        v
    }

    /// Matriz |V| de los autovectores del operador de dos pasos en k = 0 (tres generaciones): para
    /// cada estado de masa de tipo u y de tipo d (cuasi-energía positiva), su contenido de generación
    /// en u_L y en d_L; |V|_kl = |a_k†·b_l|, con las masas ordenadas (ortonormalizado en subespacios degenerados).
    pub fn sm_walk_ckm(&self) -> Vec<f64> {
        if !self.sm.active || self.sm.ng != 3 || !self.sm.quarks {
            return Vec::new();
        }
        let (a, b) = self.sm_walk_left_bases();
        let mut out = vec![0.0f64; 9];
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                let ov: C = ai.iter().zip(bj).map(|(x, y)| x.conj() * y).sum();
                out[3 * i + j] = ov.norm();
            }
        }
        out
    }

    /// Fase 14 (LHCb / CMS 2026): comprobación exacta del mecanismo GIM en el modelo estándar de
    /// tres generaciones. Compara la corriente neutra Z⁰ (T³ − sin²θ_W·Q, diagonal en sabor entre
    /// los autoestados de masa de d_L y u_L) frente a la corriente cargada W¹ (mezcla CKM no nula).
    /// Devuelve [max_offdiag_Z_d, max_offdiag_Z_u, max_offdiag_CKM, |V_ts|, |V_cb|, err_unit_CKM, dispersión_gZ_dL].
    pub fn sm_gim_check(&self) -> Vec<f64> {
        if !self.sm.active || self.sm.ng != 3 || !self.sm.quarks {
            return Vec::new();
        }
        let (u_vecs, d_vecs) = self.sm_walk_left_bases();
        let g2_sum = self.sm.g * self.sm.g + self.sm.gp * self.sm.gp;
        let s2w = if g2_sum > 1e-30 { self.sm.gp * self.sm.gp / g2_sum } else { 0.0 };
        let gz_d = -0.5 + (1.0 / 3.0) * s2w;
        let gz_u = 0.5 - (2.0 / 3.0) * s2w;
        // Corriente neutra Z⁰ en la base de sabor: universal g_Z·I₃ → matriz en base de masas
        let mut max_z_d = 0.0f64;
        let mut max_z_u = 0.0f64;
        let mut gz_diag_min = f64::INFINITY;
        let mut gz_diag_max = f64::NEG_INFINITY;
        for i in 0..3 {
            for j in 0..3 {
                let ov_d: C = d_vecs[i].iter().zip(&d_vecs[j]).map(|(x, y)| x.conj() * (gz_d * y)).sum();
                let ov_u: C = u_vecs[i].iter().zip(&u_vecs[j]).map(|(x, y)| x.conj() * (gz_u * y)).sum();
                if i == j {
                    gz_diag_min = crate::util::min_propagating_nan(gz_diag_min, ov_d.re);
                    gz_diag_max = crate::util::max_propagating_nan_ord(gz_diag_max, ov_d.re);
                } else {
                    max_z_d = crate::util::max_propagating_nan(max_z_d, ov_d.norm());
                    max_z_u = crate::util::max_propagating_nan(max_z_u, ov_u.norm());
                }
            }
        }
        // Corriente cargada W¹: V_ij = u_i†·d_j
        let mut vmat = [[cx(0.0, 0.0); 3]; 3];
        let mut max_ckm_off = 0.0f64;
        for (i, ui) in u_vecs.iter().enumerate() {
            for (j, dj) in d_vecs.iter().enumerate() {
                let ov: C = ui.iter().zip(dj).map(|(x, y)| x.conj() * y).sum();
                vmat[i][j] = ov;
                if i != j {
                    max_ckm_off = crate::util::max_propagating_nan(max_ckm_off, ov.norm());
                }
            }
        }
        let mut unit_err = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                let s: C = vmat.iter().map(|row| row[i].conj() * row[j]).sum();
                let tgt = if i == j { cx(1.0, 0.0) } else { cx(0.0, 0.0) };
                unit_err = crate::util::max_propagating_nan(unit_err, (s - tgt).norm());
            }
        }
        vec![max_z_d, max_z_u, max_ckm_off, vmat[2][1].norm(), vmat[1][2].norm(), unit_err, (gz_diag_max - gz_diag_min).abs()]
    }

    /// Fase 14: activa un campo externo BSM de bosón Z' invariante bajo SU(2)_L con cambio de sabor
    /// en el doblete de quarks Q_L (ángulo `theta_bs` en la base de masas de d_L: b_L ↔ s_L y su
    /// compañero de doblete en u_L) y acoplamiento al doblete leptónico L_L (`theta_mu` en la base de
    /// masas de e_L: μ_L y ν_μL) en los enlaces del eje `axis` (solo 3 generaciones).
    /// Con ambos ángulos en 0 se desactiva.
    pub fn set_sm_zprime_field(&mut self, axis: u32, theta_bs: f32, theta_mu: f32) {
        if !self.sm.active || self.sm.ng != 3 || !(theta_bs.is_finite() && theta_mu.is_finite()) {
            self.sm.zp_active = false;
            self.sm.zp_theta_bs = 0.0;
            self.sm.zp_theta_mu = 0.0;
            return;
        }
        let tbs = theta_bs as f64;
        let tmu = theta_mu as f64;
        if tbs == 0.0 && tmu == 0.0 {
            self.sm.zp_active = false;
            self.sm.zp_theta_bs = 0.0;
            self.sm.zp_theta_mu = 0.0;
            return;
        }
        self.sm.zp_axis = (axis as usize).min(self.dim - 1);
        self.sm.zp_theta_bs = tbs;
        self.sm.zp_theta_mu = tmu;
        self.sm.zp_active = true;
        self.sm_refresh_zprime();
    }

    /// Recomputa las matrices `zp_u_d` y `zp_u_l` en la base de sabor actual `W_d`/`W_e` cuando Z' está activo.
    fn sm_refresh_zprime(&mut self) {
        if !self.sm.zp_active {
            return;
        }
        if !self.sm.active || self.sm.ng != 3 || self.sm.wm[0].len() < 9 || self.sm.wm[1].len() < 9 {
            self.sm.zp_active = false;
            return;
        }
        let tbs = self.sm.zp_theta_bs;
        let tmu = self.sm.zp_theta_mu;
        // En base de masas de d_L: U_mass = exp(−i θ_bs σ_x^{(1,2)}) mezclando s (1) y b (2)
        let (sn, cs) = tbs.sin_cos();
        let u_mass_d = [
            cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0),
            cx(0.0, 0.0), cx(cs, 0.0), cx(0.0, -sn),
            cx(0.0, 0.0), cx(0.0, -sn), cx(cs, 0.0),
        ];
        // En base de masas de e_L: fase exp(−i θ_mu) sobre μ_L (generación 1)
        let u_mass_l = [
            cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0),
            cx(0.0, 0.0), C::from_polar(1.0, -tmu), cx(0.0, 0.0),
            cx(0.0, 0.0), cx(0.0, 0.0), cx(1.0, 0.0),
        ];
        // Rotamos a la base de sabor: U_flav = W · U_mass · W†
        let rotate_flav = |w: &[C], um: &[C; 9]| -> [C; 9] {
            let mut tmp = [cx(0.0, 0.0); 9];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for k in 0..3 {
                        s += w[i * 3 + k] * um[k * 3 + j];
                    }
                    tmp[i * 3 + j] = s;
                }
            }
            let mut out = [cx(0.0, 0.0); 9];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = cx(0.0, 0.0);
                    for k in 0..3 {
                        s += tmp[i * 3 + k] * w[j * 3 + k].conj();
                    }
                    out[i * 3 + j] = s;
                }
            }
            out
        };
        self.sm.zp_u_d = rotate_flav(&self.sm.wm[1], &u_mass_d);
        self.sm.zp_u_l = rotate_flav(&self.sm.wm[0], &u_mass_l);
    }

    /// Inyecta un autoestado de masa (generación `mass_gen` ∈ 0..ng) de un quark o leptón levógiro
    /// (`species`: 1 = e_L, 3 = u_L, 4 = d_L) rotado por W_sec a la base de sabor.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_sm_mass_state(&mut self, species: u32, mass_gen: u32, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, colour: u32) {
        if !self.sm.active || ![x, y, z, sigma, kx, ky, kz].iter().all(|v| v.is_finite()) {
            return;
        }
        let sp = (species as usize).min(6);
        let (fi, iso) = SPECIES[sp];
        if !self.sm.quarks && fi >= 2 {
            return;
        }
        let ng = self.sm.ng;
        let mg = (mass_gen as usize).min(ng - 1);
        let sec = match (fi, iso) {
            (0, _) | (1, _) => 0,
            (2, 1) | (4, _) => 1,
            _ => 2,
        };
        let f = FIELDS[fi];
        let col = if f.nc == 3 { (colour as usize).min(2) } else { 0 };
        let k = [kx as f64, ky as f64, kz as f64];
        let spinor = sm_helicity_spinor(k, f.right);
        let nt = self.sm_nt();
        let (amps, sc) = self.sm_gaussian_packet_amps([x as f64, y as f64, z as f64], sigma as f64, k);
        let blk = f.ni * f.nc;
        let rot = if f.right { &self.sm.vm[sec] } else { &self.sm.wm[sec] };
        for (i, &amp) in amps.iter().enumerate().take(self.n) {
            let a = amp * sc;
            if a.norm_sqr() == 0.0 {
                continue;
            }
            for g in 0..ng {
                let wg = rot[g * ng + mg];
                for (spn, &sp_val) in spinor.iter().enumerate() {
                    let val = a * wg * sp_val;
                    let idx = 2 * (i * nt + g * NGF + f.off + spn * blk + iso * f.nc + col);
                    self.sm.psi[idx] += val.re;
                    self.sm.psi[idx + 1] += val.im;
                }
            }
        }
        if self.sm.bosons_dynamic {
            self.sm_store_gauss_ref();
        }
    }

    /// Norma proyectada de d_L sobre los tres autoestados de masa [d_L, s_L, b_L] (vía W_d†).
    pub fn sm_down_mass_norms(&self) -> Vec<f64> {
        if !self.sm.active || !self.sm.quarks {
            return Vec::new();
        }
        let ng = self.sm.ng;
        let nt = self.sm_nt();
        let f = FIELDS[2];
        let blk = f.ni * f.nc;
        let wd = &self.sm.wm[1];
        let mut norms = vec![0.0f64; ng];
        for i in 0..self.n {
            for s in 0..2 {
                for c in 0..3 {
                    let mut fg = [cx(0.0, 0.0); 3];
                    for (g, fg_g) in fg.iter_mut().enumerate().take(ng) {
                        let o = 2 * (i * nt + g * NGF + f.off + s * blk + 3 + c);
                        *fg_g = cx(self.sm.psi[o], self.sm.psi[o + 1]);
                    }
                    for (m, norm_m) in norms.iter_mut().enumerate().take(ng) {
                        let mut proj = cx(0.0, 0.0);
                        for (g, &fgg) in fg.iter().enumerate().take(ng) {
                            proj += wd[g * ng + m].conj() * fgg;
                        }
                        *norm_m += proj.norm_sqr();
                    }
                }
            }
        }
        norms
    }
}

impl QuantumSpacetimeUniverse {
    /// Aplica el enlace unitario del Z' BSM sobre d_L (mezcla b_L ↔ s_L) y e_L (fase en μ_L)
    /// justo después del salto a lo largo del eje `zp_axis`.
    fn sm_apply_zprime_hop(&self, dst: &mut [f64]) {
        let nt = self.sm_nt();
        let ud = &self.sm.zp_u_d;
        let ul = &self.sm.zp_u_l;
        let apply3 = |u: &[C; 9], dag: bool, v: [C; 3]| -> [C; 3] {
            let mut r = [cx(0.0, 0.0); 3];
            for (i, ri) in r.iter_mut().enumerate() {
                let mut s = cx(0.0, 0.0);
                for (j, &vj) in v.iter().enumerate() {
                    let m = if dag { u[j * 3 + i].conj() } else { u[i * 3 + j] };
                    s += m * vj;
                }
                *ri = s;
            }
            r
        };
        for i in 0..self.n {
            // Doblete completo Q_L = (u_L, d_L): FIELDS[2], iso ∈ {0, 1}, 3 colores.
            // Rotar ambos componentes del doblete con la misma unitaria de sabor preserva
            // exactamente la invariancia gauge SU(2)_L y las leyes de Gauss de SU(3)×SU(2)×U(1)_Y.
            if self.sm.quarks {
                let f = FIELDS[2];
                let blk = f.ni * f.nc;
                for s in 0..2 {
                    let dag = Self::sm_dir(&f, s) < 0;
                    for iso in 0..2 {
                        for c in 0..3 {
                            let lane = iso * 3 + c;
                            let mut v = [cx(0.0, 0.0); 3];
                            for (g, vg) in v.iter_mut().enumerate() {
                                let o = 2 * (i * nt + g * NGF + f.off + s * blk + lane);
                                *vg = cx(dst[o], dst[o + 1]);
                            }
                            let r = apply3(ud, dag, v);
                            for (g, &rg) in r.iter().enumerate() {
                                let o = 2 * (i * nt + g * NGF + f.off + s * blk + lane);
                                dst[o] = rg.re;
                                dst[o + 1] = rg.im;
                            }
                        }
                    }
                }
            }
            // Doblete completo L_L = (ν_L, e_L): FIELDS[0], iso ∈ {0, 1}, 1 color.
            let fl = FIELDS[0];
            let blkl = fl.ni * fl.nc;
            for s in 0..2 {
                let dag = Self::sm_dir(&fl, s) < 0;
                for iso in 0..2 {
                    let mut v = [cx(0.0, 0.0); 3];
                    for (g, vg) in v.iter_mut().enumerate() {
                        let o = 2 * (i * nt + g * NGF + fl.off + s * blkl + iso);
                        *vg = cx(dst[o], dst[o + 1]);
                    }
                    let r = apply3(ul, dag, v);
                    for (g, &rg) in r.iter().enumerate() {
                        let o = 2 * (i * nt + g * NGF + fl.off + s * blkl + iso);
                        dst[o] = rg.re;
                        dst[o + 1] = rg.im;
                    }
                }
            }
        }
    }
}
