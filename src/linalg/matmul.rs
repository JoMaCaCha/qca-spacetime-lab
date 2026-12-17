//! Multiplicación densa de matrices complejas y reales (con aceleración WASM SIMD128)
//! y exponencial real 4×4 simpléctica (Padé [6/6]).

use super::{cz, C};
use crate::util::cx;

/// Producto de matrices cuadradas complejas `m × m` (fila mayor) escribiendo en `out`.
pub fn mat_mul_into(a: &[C], b: &[C], m: usize, out: &mut [C]) {
    let Some(n2) = m.checked_mul(m) else {
        return;
    };
    if a.len() < n2 || b.len() < n2 || out.len() < n2 {
        return;
    }
    out[..n2].fill(cz());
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
            let out_row = &mut out[i * m..(i + 1) * m];
            for k in 0..m {
                let aik = a[i * m + k];
                if aik.re == 0.0 && aik.im == 0.0 {
                    continue;
                }
                let b_row = &b[k * m..(k + 1) * m];
                for (dst, &bkj) in out_row.iter_mut().zip(b_row.iter()) {
                    *dst += aik * bkj;
                }
            }
        }
    }
}

/// Producto de matriz real `a` (`m × m`) por matriz compleja `b` (`m × m`) escribiendo en `out`.
/// Orden `i-k-j` contiguo por filas; reduce a la mitad multiplicaciones y ancho de banda frente a `mat_mul_into`.
pub fn mat_mul_real_cx_into(a: &[f64], b: &[C], m: usize, out: &mut [C]) {
    let Some(n2) = m.checked_mul(m) else {
        return;
    };
    if a.len() < n2 || b.len() < n2 || out.len() < n2 {
        return;
    }
    out[..n2].fill(cz());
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
pub fn mat_mul_cx_real_into(a: &[C], b: &[f64], m: usize, out: &mut [C]) {
    let Some(n2) = m.checked_mul(m) else {
        return;
    };
    if a.len() < n2 || b.len() < n2 || out.len() < n2 {
        return;
    }
    out[..n2].fill(cz());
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

/// Producto de matrices cuadradas complejas `m × m` (fila mayor).
pub fn mat_mul(a: &[C], b: &[C], m: usize) -> Vec<C> {
    let Some(n2) = m.checked_mul(m) else {
        return Vec::new();
    };
    let mut out = vec![cz(); n2];
    mat_mul_into(a, b, m, &mut out);
    out
}

/// Adjunta `A†` de una matriz compleja `m × m`.
pub fn mat_dag(a: &[C], m: usize) -> Vec<C> {
    let Some(n2) = m.checked_mul(m) else {
        return Vec::new();
    };
    if a.len() < n2 {
        return Vec::new();
    }
    let mut out = vec![cz(); n2];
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
pub fn mat_mul_dag_hermitian_into(a: &[C], b: &[C], m: usize, out: &mut [C]) {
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
            let mut acc = cz();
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

#[inline]
fn mat4_mul_real(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i * 4 + k];
            for j in 0..4 {
                out[i * 4 + j] += aik * b[k * 4 + j];
            }
        }
    }
    out
}

/// Resuelve `D · X = N` para matrices reales 4 × 4 con pivoteo parcial (sin reservas en heap).
fn solve_4x4_real_mat(mut d: [f64; 16], mut n: [f64; 16]) -> Option<[f64; 16]> {
    for col in 0..4 {
        let mut piv = col;
        let mut best = d[col * 4 + col].abs();
        for r in (col + 1)..4 {
            let a = d[r * 4 + col].abs();
            if a > best {
                best = a;
                piv = r;
            }
        }
        if !best.is_finite() || best <= 1e-300 {
            return None;
        }
        if piv != col {
            for j in 0..4 {
                d.swap(col * 4 + j, piv * 4 + j);
                n.swap(col * 4 + j, piv * 4 + j);
            }
        }
        let diag = d[col * 4 + col];
        for r in (col + 1)..4 {
            let fac = d[r * 4 + col] / diag;
            d[r * 4 + col] = 0.0;
            for j in (col + 1)..4 {
                d[r * 4 + j] -= fac * d[col * 4 + j];
            }
            for j in 0..4 {
                n[r * 4 + j] -= fac * n[col * 4 + j];
            }
        }
    }
    let mut x = [0.0f64; 16];
    for col in 0..4 {
        for r in (0..4).rev() {
            let mut s = n[r * 4 + col];
            for j in (r + 1)..4 {
                s -= d[r * 4 + j] * x[j * 4 + col];
            }
            let val = s / d[r * 4 + r];
            if !val.is_finite() {
                return None;
            }
            x[r * 4 + col] = val;
        }
    }
    Some(x)
}

/// Exponencial matricial real 4 × 4 exacta (Padé diagonal [6/6] con escalado y cuadratura).
/// Preserva la unitariedad / estructura simpléctica incluso para ω ≫ 1 con γ = 0 sin asignar en heap.
pub fn expm4_real(m: &[f64; 16]) -> [f64; 16] {
    let mut norm_inf = 0.0f64;
    for i in 0..4 {
        let row: f64 = (0..4).map(|j| m[i * 4 + j].abs()).sum();
        if !row.is_finite() {
            return [f64::NAN; 16];
        }
        if row > norm_inf {
            norm_inf = row;
        }
    }
    let s: u32 = if norm_inf > 0.25 {
        ((norm_inf / 0.25).log2().ceil().max(0.0) as u32).min(40)
    } else {
        0
    };
    let scale = 2.0_f64.powi(-(s as i32));
    let mut a = [0.0f64; 16];
    for i in 0..16 {
        a[i] = m[i] * scale;
    }
    let a2 = mat4_mul_real(&a, &a);
    let a4 = mat4_mul_real(&a2, &a2);
    let a6 = mat4_mul_real(&a4, &a2);
    const B: [f64; 7] = [665_280.0, 332_640.0, 75_600.0, 10_080.0, 840.0, 42.0, 1.0];
    let mut u_inner = [0.0f64; 16];
    let mut v = [0.0f64; 16];
    for i in 0..16 {
        let id = if i % 5 == 0 { 1.0 } else { 0.0 };
        u_inner[i] = B[1] * id + B[3] * a2[i] + B[5] * a4[i];
        v[i] = B[0] * id + B[2] * a2[i] + B[4] * a4[i] + B[6] * a6[i];
    }
    let u = mat4_mul_real(&a, &u_inner);
    let mut num = [0.0f64; 16];
    let mut den = [0.0f64; 16];
    for i in 0..16 {
        num[i] = v[i] + u[i];
        den[i] = v[i] - u[i];
    }
    let Some(mut e) = solve_4x4_real_mat(den, num) else {
        return [f64::NAN; 16];
    };
    for _ in 0..s {
        e = mat4_mul_real(&e, &e);
        if e.iter().any(|x| !x.is_finite()) {
            return [f64::NAN; 16];
        }
    }
    e
}
