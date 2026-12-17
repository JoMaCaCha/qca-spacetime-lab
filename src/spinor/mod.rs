//! Caminatas de espinores en f64: el Dirac 3D de 4 componentes (§2.16) y el fermión de Weyl de
//! 2 componentes (§2.17), en 3D o en 2D con k_z fijo.
//!
//! Cada subpaso pasa el espinor a la base propia de su eje (α_a = τ_x⊗σ_a en Dirac, σ_a en Weyl) y
//! mueve sus componentes: las de autovalor +1 una celda en +a y las de −1 una celda en −a. En los
//! bombeos de Higashikawa et al. solo se mueve una de las dos. Con el U(1) de §2.9 o el SU(N) de
//! §2.11, lo que salta de r a r + â toma U_a(r) y lo que va en contra, U_a(r)†. La corriente de cada
//! eje se toma en esa base, antes del salto: la norma que cruza cada enlace es exactamente J, así
//! que la ley de Gauss se conserva exactamente.
//!
//! El estado vive en f64 (las pruebas de Gauss y de las inestabilidades del condensado lo piden) y
//! se copia en f32 a `buffer_read` para el render y los análisis genéricos. Es la función de onda
//! de una partícula, no un campo cuantizado: no hay mar de Dirac ni estadística de Fermi.

mod api;
mod evolution;
mod packets;

pub(crate) use packets::SpinorPacketSpec;

use crate::linalg::eig;
use crate::sun::C;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Matriz 4×4 compleja (con 2 componentes se usa el bloque 2×2 de arriba a la izquierda).
pub type M4 = [[C; 4]; 4];

pub use crate::util::cx;

pub fn m4_zero() -> M4 {
    [[cx(0.0, 0.0); 4]; 4]
}

pub fn m4_identity() -> M4 {
    let mut m = m4_zero();
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = cx(1.0, 0.0);
    }
    m
}

pub fn m4_mul(a: &M4, b: &M4) -> M4 {
    let mut r = m4_zero();
    for i in 0..4 {
        for j in 0..4 {
            let mut s = cx(0.0, 0.0);
            for k in 0..4 {
                s += a[i][k] * b[k][j];
            }
            r[i][j] = s;
        }
    }
    r
}

pub fn m4_dag(a: &M4) -> M4 {
    let mut r = m4_zero();
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = a[j][i].conj();
        }
    }
    r
}

#[cfg(test)]
pub fn m4_add(a: &M4, b: &M4, sb: C) -> M4 {
    let mut r = *a;
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] += sb * b[i][j];
        }
    }
    r
}

pub fn m4_apply(a: &M4, v: &[C; 4]) -> [C; 4] {
    let mut r = [cx(0.0, 0.0); 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i] += a[i][j] * v[j];
        }
    }
    r
}

/// Producto de Kronecker de dos matrices 2×2 (índice 2·i + j).
pub fn kron2(a: &[[C; 2]; 2], b: &[[C; 2]; 2]) -> M4 {
    let mut r = m4_zero();
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..2 {
                    r[2 * i + k][2 * j + l] = a[i][j] * b[k][l];
                }
            }
        }
    }
    r
}

pub fn pauli(a: usize) -> [[C; 2]; 2] {
    let (o, z) = (cx(1.0, 0.0), cx(0.0, 0.0));
    match a {
        0 => [[z, o], [o, z]],
        1 => [[z, cx(0.0, -1.0)], [cx(0.0, 1.0), z]],
        2 => [[o, z], [z, cx(-1.0, 0.0)]],
        _ => [[o, z], [z, o]],
    }
}

/// Columnas = autovectores de σ_a (autovalor +1 primero).
pub fn pauli_eigenbasis(a: usize) -> [[C; 2]; 2] {
    let s = FRAC_1_SQRT_2;
    match a {
        0 => [[cx(s, 0.0), cx(s, 0.0)], [cx(s, 0.0), cx(-s, 0.0)]],
        1 => [[cx(s, 0.0), cx(s, 0.0)], [cx(0.0, s), cx(0.0, -s)]],
        _ => [[cx(1.0, 0.0), cx(0.0, 0.0)], [cx(0.0, 0.0), cx(1.0, 0.0)]],
    }
}

/// Matriz 4×4 de Dirac: τ_a ⊗ σ_b (a, b = 0, 1, 2 para x, y, z; 3 = identidad).
pub fn dirac_matrix(tau: usize, sigma: usize) -> M4 {
    kron2(&pauli(tau), &pauli(sigma))
}

#[cfg(test)]
/// β = τ_z ⊗ 1.
pub fn beta4() -> M4 {
    dirac_matrix(2, 3)
}

#[cfg(test)]
/// α_a = τ_x ⊗ σ_a.
pub fn alpha4(a: usize) -> M4 {
    dirac_matrix(0, a)
}

#[cfg(test)]
/// B₂ = τ_y ⊗ 1: anticonmuta con β y con las tres α (la masa "axial" de §2.18).
pub fn b2_matrix() -> M4 {
    dirac_matrix(1, 3)
}

/// Base propia del eje a: Dirac, V_a = H ⊗ R_a (V_a†·α_a·V_a = τ_z⊗σ_z = diag(+, −, −, +));
/// Weyl, R_a (R_a†·σ_a·R_a = σ_z).
pub fn axis_basis(ns: usize, a: usize) -> M4 {
    let r = pauli_eigenbasis(a);
    if ns == 4 {
        kron2(&pauli_eigenbasis(0), &r)
    } else {
        let mut m = m4_zero();
        for i in 0..2 {
            for j in 0..2 {
                m[i][j] = r[i][j];
            }
        }
        m[2][2] = cx(1.0, 0.0);
        m[3][3] = cx(1.0, 0.0);
        m
    }
}

/// Un subpaso: eje y desplazamiento de cada componente en la base propia del eje
/// (+1: avanza en +a; −1: retrocede; 0: se queda).
#[derive(Clone, Copy, Debug)]
pub struct Sub {
    pub axis: usize,
    pub sign: [i8; 4],
}

pub struct SpinorWalk {
    pub active: bool,
    /// Componentes de espín: 4 (Dirac 3D) o 2 (Weyl).
    pub ns: usize,
    pub weyl: bool,
    /// Dirac: orden fijo x, y, z (true) o alternado (false, por defecto).
    pub fixed_order: bool,
    /// Weyl: 0 = orden fijo, 1 = alternado, 2 = bombeos selectivos de espín.
    pub variant: u32,
    /// 2D con k_z fijo: los saltos en z pasan a ser las fases e^{∓ik_z}.
    pub slice: bool,
    pub kz: f64,
    pub psi: Vec<f64>,
    pub tmp: Vec<f64>,
    /// Búfer reutilizado para `spinor_matter_energy` (evita clonar `psi` y asignar `tmp` en cada llamada).
    pub energy_buf: Vec<f64>,
    /// Paquetes evolucionados por partes (cada uno con el mismo campo, §3.13).
    pub parts: Vec<Vec<f64>>,
    pub part_centers: Vec<[f64; 3]>,
    pub parts_mode: bool,
    /// Partes distinguibles: cada paquete es una partícula propia y el campo lo crean
    /// Σ_p ρ(ψ_p) y Σ_p J(ψ_p), sin los términos de interferencia entre partes.
    pub distinct: bool,
    /// (cos qA, sin qA) por enlace en f64.
    pub ph: Vec<f64>,
    pub ph_valid: bool,
    pub ph_gen: u64,
    pub seq: [Vec<Sub>; 2],
    pub mat_in: [Vec<M4>; 2],
    pub mat_out: [M4; 2],
    /// 0 = masa uniforme (Dirac) o sin masa (Weyl); 1 = masa compleja de la cuerda (§2.18);
    /// 2 = Yukawa con el Higgs adjunto (§3.9, Jackiw–Rebbi).
    pub mass_kind: u32,
    pub mass_cell: Vec<f64>,
    /// Dirección del espín de los paquetes que se inyectan.
    pub spin_dir: [f64; 3],
    /// Centro de referencia para los centroides lineales (el último paquete inyectado).
    pub center: [f64; 3],
    pub defer_mirror: bool,
    /// Flujo neto de norma por eje en el último paso (Σ|P₊ψ|² − |P₋ψ|² de sus subpasos).
    pub flux: [f64; 3],
    /// El mismo flujo para cada parte (la velocidad exacta de cada paquete).
    pub part_flux: Vec<[f64; 3]>,
    pub track_flux: bool,
    /// Cuerda de Higgs: devanado, m₀ y ξ (§2.18); 0 = sin cuerda.
    pub string_winding: i32,
    pub string_m0: f64,
    pub string_xi: f64,
    pub string_cores: [[f64; 2]; 2],
    /// Los paquetes se construyen en el gauge con A ≈ 0 junto a r₀ (momento cinético k₀); sin
    /// esta compensación, un gaussiano en el gauge de Landau lleva el momento cinético −q·A(r₀).
    pub gauge_compensation: bool,
}

impl SpinorWalk {
    pub fn new() -> Self {
        SpinorWalk {
            active: false,
            ns: 4,
            weyl: false,
            fixed_order: false,
            variant: 0,
            slice: false,
            kz: 0.0,
            psi: Vec::new(),
            tmp: Vec::new(),
            energy_buf: Vec::new(),
            parts: Vec::new(),
            part_centers: Vec::new(),
            parts_mode: false,
            distinct: false,
            ph: Vec::new(),
            ph_valid: false,
            ph_gen: 0,
            seq: [Vec::new(), Vec::new()],
            mat_in: [Vec::new(), Vec::new()],
            mat_out: [m4_identity(), m4_identity()],
            mass_kind: 0,
            mass_cell: Vec::new(),
            spin_dir: [0.0, 0.0, 1.0],
            center: [0.0; 3],
            defer_mirror: false,
            flux: [0.0; 3],
            part_flux: Vec::new(),
            track_flux: false,
            string_winding: 0,
            string_m0: 0.6,
            string_xi: 1.5,
            string_cores: [[0.0; 2]; 2],
            gauge_compensation: true,
        }
    }

    /// ¿El orden de los subpasos cambia entre pasos pares e impares?
    pub fn alternating(&self) -> bool {
        if self.weyl {
            self.variant == 1
        } else {
            !self.fixed_order
        }
    }

    /// Pasos por período del operador de Floquet (1 o 2).
    pub fn period(&self) -> usize {
        if self.alternating() {
            2
        } else {
            1
        }
    }

    /// Precalcula las secuencias de subpasos y las matrices de cambio de base.
    pub fn rebuild(&mut self) {
        let ns = self.ns;
        let walk = |axis: usize| -> Sub {
            if ns == 4 {
                Sub { axis, sign: [1, -1, -1, 1] }
            } else {
                Sub { axis, sign: [1, -1, 0, 0] }
            }
        };
        let pump = |axis: usize, plus: bool| -> Sub {
            if plus {
                Sub { axis, sign: [1, 0, 0, 0] }
            } else {
                Sub { axis, sign: [0, -1, 0, 0] }
            }
        };
        let (even, odd): (Vec<Sub>, Vec<Sub>) = if self.weyl && self.variant == 2 {
            // U = U₁⁻·U₃⁻·U₂⁻·U₃⁺·U₁⁺·U₃⁻·U₂⁺·U₃⁺ (de derecha a izquierda)
            let s = vec![pump(2, true), pump(1, true), pump(2, false), pump(0, true), pump(2, true), pump(1, false), pump(2, false), pump(0, false)];
            (s.clone(), s)
        } else {
            let fwd = vec![walk(0), walk(1), walk(2)];
            let back = vec![walk(2), walk(1), walk(0)];
            if self.alternating() {
                (fwd, back)
            } else {
                (fwd.clone(), fwd)
            }
        };
        for (p, s) in [even, odd].into_iter().enumerate() {
            let mut prev = m4_identity();
            let mut mats = Vec::with_capacity(s.len());
            for sub in &s {
                let v = axis_basis(ns, sub.axis);
                mats.push(m4_mul(&m4_dag(&v), &prev));
                prev = v;
            }
            self.mat_out[p] = prev;
            self.mat_in[p] = mats;
            self.seq[p] = s;
        }
    }
}

/// Paso de masa uniforme M(m) = exp(−imβ) = diag(e^{−im}, e^{−im}, e^{im}, e^{im}).
pub fn mass_matrix(m: f64) -> M4 {
    let mut r = m4_zero();
    let (e1, e2) = (C::from_polar(1.0, -m), C::from_polar(1.0, m));
    r[0][0] = e1;
    r[1][1] = e1;
    r[2][2] = e2;
    r[3][3] = e2;
    r
}

/// Proyector P₊ = ½(1 − S/s) de un operador unitario W de dos bandas (S = (W − W†)/2i,
/// s² = Tr S²/n). Devuelve None si s < 10⁻⁹ o si S² no es proporcional a 1 (entonces hay que
/// diagonalizar).
pub fn band_projector_s(w: &M4, ns: usize, band: i32) -> Option<M4> {
    let wd = m4_dag(w);
    let mut s = m4_zero();
    for i in 0..ns {
        for j in 0..ns {
            s[i][j] = (w[i][j] - wd[i][j]) / cx(0.0, 2.0);
        }
    }
    let s2 = m4_mul(&s, &s);
    let tr: f64 = (0..ns).map(|i| s2[i][i].re).sum::<f64>() / ns as f64;
    if tr < 1e-18 {
        return None;
    }
    let mut dev = 0.0f64;
    for (i, row) in s2.iter().enumerate().take(ns) {
        for (j, &val) in row.iter().enumerate().take(ns) {
            let target = if i == j { tr } else { 0.0 };
            dev = dev.max((val - cx(target, 0.0)).norm());
        }
    }
    if dev > 1e-9 * tr.max(1e-12) {
        return None;
    }
    let sn = tr.sqrt();
    let sign = if band >= 0 { -1.0 } else { 1.0 };
    let mut p = m4_zero();
    for i in 0..ns {
        for j in 0..ns {
            p[i][j] = s[i][j] * (0.5 * sign / sn);
        }
        p[i][i] += cx(0.5, 0.0);
    }
    Some(p)
}

/// Proyector sobre la banda (cuasi-energía positiva si band = +1) por diagonalización,
/// con ortonormalización DGKS de los autovectores seleccionados y trato simétrico de |ω| = π.
pub fn band_projector_eig(w: &M4, ns: usize, band: i32) -> M4 {
    let ns = ns.min(4);
    let mut a = vec![cx(0.0, 0.0); ns * ns];
    for (i, row) in w.iter().enumerate().take(ns) {
        a[i * ns..(i + 1) * ns].copy_from_slice(&row[..ns]);
    }
    let e = eig(a, ns);
    // Gram–Schmidt directo en pila sobre `[[C; 4]; 4]` (sin `Vec<Vec<C>>` por punto k).
    let mut ortho = [[cx(0.0, 0.0); 4]; 4];
    let mut n_ortho = 0usize;
    for (l, v) in e.values.iter().zip(e.vectors.iter()) {
        let om = -l.arg();
        let want = if band >= 0 {
            om > 0.0 && om.abs() < PI - 1e-12
        } else {
            om < 0.0 && om.abs() < PI - 1e-12
        };
        if !want || v.len() < ns || n_ortho >= ns {
            continue;
        }
        let mut cur = [cx(0.0, 0.0); 4];
        cur[..ns].copy_from_slice(&v[..ns]);
        for _ in 0..2 {
            for prev in ortho.iter().take(n_ortho) {
                let mut dot = cx(0.0, 0.0);
                for (p, &c) in prev.iter().zip(cur.iter()).take(ns) {
                    dot += p.conj() * c;
                }
                for (c, &p) in cur.iter_mut().zip(prev.iter()).take(ns) {
                    *c -= p * dot;
                }
            }
        }
        let nrm = cur.iter().take(ns).map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if nrm > 1e-12 && nrm.is_finite() {
            for c in cur.iter_mut().take(ns) {
                *c /= nrm;
            }
            ortho[n_ortho] = cur;
            n_ortho += 1;
        }
    }
    let mut p = m4_zero();
    for u in ortho.iter().take(n_ortho) {
        for i in 0..ns {
            for j in 0..ns {
                p[i][j] += u[i] * u[j].conj();
            }
        }
    }
    p
}

#[inline(always)]
pub(super) fn ld<const NC: usize>(b: &[f64], o: usize) -> [C; 3] {
    let mut v = [cx(0.0, 0.0); 3];
    for a in 0..NC {
        v[a] = cx(b[o + 2 * a], b[o + 2 * a + 1]);
    }
    v
}

#[inline(always)]
pub(super) fn st<const NC: usize>(b: &mut [f64], o: usize, v: &[C; 3]) {
    for a in 0..NC {
        b[o + 2 * a] = v[a].re;
        b[o + 2 * a + 1] = v[a].im;
    }
}

