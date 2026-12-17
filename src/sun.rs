//! Álgebra de SU(N) para N = 2 y 3 (§2.11): matrices complejas N×N en un arreglo fijo de 9
//! entradas (fila mayor), cuaterniones de SU(2) compartidos (`Quat`), generadores T^c = σ^c/2 o λ^c/2
//! con Tr(T^a·T^b) = ½·δ_ab, y la exponencial exacta exp(−iθ·T): cerrada en SU(2) y por
//! Cayley–Hamilton en SU(3) (Morningstar y Peardon, 2004).

use rustfft::num_complex::Complex;

pub type C = Complex<f64>;

/// SU(2) como cuaternión: U = u₀·1 + i·(u₁σ₁ + u₂σ₂ + u₃σ₃). Las sumas de matrices de SU(2) siguen
/// teniendo esa forma, el producto cuesta 16 multiplicaciones reales y Im Tr(T^c·M) = m_c.
pub type Quat = [f64; 4];

// Garantías de diseño en tiempo de compilación usadas por las cargas/almacenes SIMD128 de `C` y `Quat`.
const _: () = {
    assert!(core::mem::size_of::<C>() == 16);
    assert!(core::mem::offset_of!(C, re) == 0);
    assert!(core::mem::offset_of!(C, im) == 8);
    assert!(core::mem::size_of::<Quat>() == 32);
};

#[inline(always)]
pub fn quat_load(m: &[f64]) -> Quat {
    [m[0], m[3], m[2], m[1]]
}

#[inline(always)]
pub fn quat_store(q: &Quat, m: &mut [f64]) {
    m[0] = q[0];
    m[1] = q[3];
    m[2] = q[2];
    m[3] = q[1];
    m[4] = -q[2];
    m[5] = q[1];
    m[6] = q[0];
    m[7] = -q[3];
}

#[inline(always)]
pub fn quat_conj(q: &Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline(always)]
pub fn quat_reunitarize(q: &mut Quat) {
    let scale = q[0].abs().max(q[1].abs()).max(q[2].abs()).max(q[3].abs());
    if scale.is_finite() && scale > 0.0 {
        let inv_s = 1.0 / scale;
        let (q0, q1, q2, q3) = (q[0] * inv_s, q[1] * inv_s, q[2] * inv_s, q[3] * inv_s);
        let n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        if n2 > 0.0 && n2.is_finite() {
            let inv_n = 1.0 / n2.sqrt();
            q[0] = q0 * inv_n;
            q[1] = q1 * inv_n;
            q[2] = q2 * inv_n;
            q[3] = q3 * inv_n;
            return;
        }
    }
    *q = [1.0, 0.0, 0.0, 0.0];
}

#[inline(always)]
pub fn quat_exp_minus_i(theta: &[f64]) -> Quat {
    if theta.len() < 3 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let (x, y, z) = (theta[0], theta[1], theta[2]);
    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let sc = x.abs().max(y.abs()).max(z.abs());
    if sc < 1e-300 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let (sx, sy, sz) = (x / sc, y / sc, z / sc);
    let snrm = (sx * sx + sy * sy + sz * sz).sqrt();
    let nrm = snrm * sc;
    if !nrm.is_finite() {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let (sn, cs) = (0.5 * nrm).sin_cos();
    let k = -sn / snrm;
    [cs, k * sx, k * sy, k * sz]
}

/// Producto de cuaterniones SU(2) en base de Pauli `q = a₀I + i(a·σ)`:
/// `a·b = (a₀b₀ − a·b, a₀b + b₀a − a×b)` (el signo `−` en el producto cruz proviene de `(iσ_j)(iσ_k) = −iε_{jkl}σ_l`).
/// Para la convención estándar de Hamilton (`i·j = +k`, `+ a×b`), usar [`quat_mul_hamilton`].
#[inline(always)]
pub fn quat_mul(a: &Quat, b: &Quat) -> Quat {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        // SAFETY: `b` es `[f64; 4]` (32 bytes verificados por aserción `const`); `v128_load` en wasm32
        // admite alineación de 1 byte y lee 16 bytes en `b[0..2]` y `b[2..4]`.
        let (b01, b23) = unsafe {
            (
                v128_load(b.as_ptr() as *const v128),
                v128_load(b.as_ptr().add(2) as *const v128),
            )
        };
        let b10 = i64x2_shuffle::<1, 0>(b01, b01);
        let b32 = i64x2_shuffle::<1, 0>(b23, b23);
        let sign_lo = u64x2(0x8000_0000_0000_0000, 0);
        let sign_hi = u64x2(0, 0x8000_0000_0000_0000);
        let a0 = f64x2_splat(a[0]);
        let a1 = f64x2_splat(a[1]);
        let a2 = f64x2_splat(a[2]);
        let a3 = f64x2_splat(a[3]);
        let lo = f64x2_add(
            f64x2_add(f64x2_mul(a0, b01), f64x2_mul(a1, v128_xor(b10, sign_lo))),
            f64x2_sub(f64x2_mul(a3, v128_xor(b32, sign_lo)), f64x2_mul(a2, b23)),
        );
        let hi = f64x2_add(
            f64x2_add(f64x2_mul(a0, b23), f64x2_mul(a1, v128_xor(b32, sign_hi))),
            f64x2_add(f64x2_mul(a2, b01), f64x2_mul(a3, v128_xor(b10, sign_lo))),
        );
        let mut out = [0.0f64; 4];
        // SAFETY: `out` es `[f64; 4]` (32 bytes); los dos `v128_store` escriben `out[0..2]` y `out[2..4]`.
        unsafe {
            v128_store(out.as_mut_ptr() as *mut v128, lo);
            v128_store(out.as_mut_ptr().add(2) as *mut v128, hi);
        }
        out
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + b[0] * a[1] - (a[2] * b[3] - a[3] * b[2]),
        a[0] * b[2] + b[0] * a[2] - (a[3] * b[1] - a[1] * b[3]),
        a[0] * b[3] + b[0] * a[3] - (a[1] * b[2] - a[2] * b[1]),
    ]
}

/// Producto de cuaterniones en la convención estándar de Hamilton (`i·j = +k`):
/// `a·b = (a₀b₀ − a·b, a₀b + b₀a + a×b)`.
/// Para la convención de Pauli SU(2) (`I + i a·σ`, `− a×b`), usar [`quat_mul`].
#[inline(always)]
pub fn quat_mul_hamilton(a: &Quat, b: &Quat) -> Quat {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Aplica un enlace SU(2) en forma de cuaternión `U = q₀·1 + i·(q₁σ₁ + q₂σ₂ + q₃σ₃)` sobre un doblete `[v₀, v₁]`.
#[inline(always)]
pub fn quat_apply_doublet(q: &Quat, v: [C; 2]) -> [C; 2] {
    let u00 = c(q[0], q[3]);
    let u01 = c(q[2], q[1]);
    let u10 = c(-q[2], q[1]);
    let u11 = c(q[0], -q[3]);
    [u00 * v[0] + u01 * v[1], u10 * v[0] + u11 * v[1]]
}

/// Aplica el adjunto `U†` de un enlace SU(2) (`q* = [q₀, −q₁, −q₂, −q₃]`) sobre un doblete `[v₀, v₁]`.
#[inline(always)]
pub fn quat_apply_dag_doublet(q: &Quat, v: [C; 2]) -> [C; 2] {
    let u00 = c(q[0], -q[3]);
    let u01 = c(-q[2], -q[1]);
    let u10 = c(q[2], -q[1]);
    let u11 = c(q[0], q[3]);
    [u00 * v[0] + u01 * v[1], u10 * v[0] + u11 * v[1]]
}

/// Carga de color SU(2) `v†·(σ^c/2)·v` directamente en 3 operaciones reales sin bucle disperso (P2-10).
#[inline(always)]
pub fn su2_charge_doublet(v: [C; 2]) -> [f64; 3] {
    [
        v[0].re * v[1].re + v[0].im * v[1].im,
        v[0].re * v[1].im - v[0].im * v[1].re,
        0.5 * (v[0].norm_sqr() - v[1].norm_sqr()),
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub n: usize,
    pub a: [C; 9],
}

use crate::util::cx as c;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod simd_c64 {
    use super::C;
    use core::arch::wasm32::*;

    /// Carga segura de `Complex<f64>` (16 bytes `[re, im]`, diseño verificado por aserción `const`).
    #[inline(always)]
    pub(crate) fn load(z: &C) -> v128 {
        // SAFETY: `&C` apunta a 16 bytes legibles con `offset_of!(C, re) == 0`, `offset_of!(C, im) == 8`;
        // en wasm32+simd128 `v128_load` admite alineación de 1 byte.
        unsafe { v128_load(z as *const C as *const v128) }
    }

    /// Almacén seguro en `Complex<f64>` (16 bytes `[re, im]`, diseño verificado por aserción `const`).
    #[inline(always)]
    pub(crate) fn store(dst: &mut C, v: v128) {
        // SAFETY: `&mut C` apunta a 16 bytes escribibles exclusivos de `Complex<f64>`;
        // en wasm32+simd128 `v128_store` admite alineación de 1 byte.
        unsafe { v128_store(dst as *mut C as *mut v128, v) }
    }

    /// Acumula a·b en (p1, p2): resultado final es p1 + flip_lo(p2).
    #[inline(always)]
    pub(crate) fn mac_ab(a: v128, b: v128, b_sw: v128, p1: &mut v128, p2: &mut v128) {
        let a_re = i64x2_shuffle::<0, 0>(a, a);
        let a_im = i64x2_shuffle::<1, 1>(a, a);
        *p1 = f64x2_add(*p1, f64x2_mul(a_re, b));
        *p2 = f64x2_add(*p2, f64x2_mul(a_im, b_sw));
    }

    /// Convierte (p1, p2) en [p1.0 − p2.0, p1.1 + p2.1] (para Σ a·b).
    #[inline(always)]
    pub(crate) fn finish_ab(p1: v128, p2: v128) -> v128 {
        let sign_lo = u64x2(0x8000_0000_0000_0000, 0);
        f64x2_add(p1, v128_xor(p2, sign_lo))
    }

    /// Convierte (p1, p2) en [p1.0 + p2.0, p1.1 − p2.1] (para Σ a*·b).
    #[inline(always)]
    pub(crate) fn finish_conj_a(p1: v128, p2: v128) -> v128 {
        let sign_hi = u64x2(0, 0x8000_0000_0000_0000);
        f64x2_add(p1, v128_xor(p2, sign_hi))
    }

    /// Producto complejo único a·b.
    #[inline(always)]
    pub(crate) fn cmul(a: v128, b: v128) -> v128 {
        let a_re = i64x2_shuffle::<0, 0>(a, a);
        let a_im = i64x2_shuffle::<1, 1>(a, a);
        let b_sw = i64x2_shuffle::<1, 0>(b, b);
        let p1 = f64x2_mul(a_re, b);
        let p2 = f64x2_mul(a_im, b_sw);
        finish_ab(p1, p2)
    }
}

#[inline]
fn mul_n<const N: usize>(a: &[C; 9], b: &[C; 9]) -> [C; 9] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut r = [c(0.0, 0.0); 9];
        let mut bv = [f64x2_splat(0.0); 9];
        let mut bsw = [f64x2_splat(0.0); 9];
        for k in 0..N {
            for j in 0..N {
                let v = simd_c64::load(&b[k * 3 + j]);
                bv[k * 3 + j] = v;
                bsw[k * 3 + j] = i64x2_shuffle::<1, 0>(v, v);
            }
        }
        for i in 0..N {
            let mut av = [f64x2_splat(0.0); 3];
            for (k, avk) in av.iter_mut().enumerate().take(N) {
                *avk = simd_c64::load(&a[i * 3 + k]);
            }
            for j in 0..N {
                let mut p1 = f64x2_splat(0.0);
                let mut p2 = f64x2_splat(0.0);
                for (k, &avk) in av.iter().enumerate().take(N) {
                    simd_c64::mac_ab(avk, bv[k * 3 + j], bsw[k * 3 + j], &mut p1, &mut p2);
                }
                simd_c64::store(&mut r[i * 3 + j], simd_c64::finish_ab(p1, p2));
            }
        }
        r
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut r = [c(0.0, 0.0); 9];
        for i in 0..N {
            for j in 0..N {
                let mut s = c(0.0, 0.0);
                for k in 0..N {
                    s += a[i * 3 + k] * b[k * 3 + j];
                }
                r[i * 3 + j] = s;
            }
        }
        r
    }
}

#[inline]
fn dag_mul_n<const N: usize>(a: &[C; 9], b: &[C; 9]) -> [C; 9] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut r = [c(0.0, 0.0); 9];
        let mut bv = [f64x2_splat(0.0); 9];
        let mut bsw = [f64x2_splat(0.0); 9];
        for k in 0..N {
            for j in 0..N {
                let v = simd_c64::load(&b[k * 3 + j]);
                bv[k * 3 + j] = v;
                bsw[k * 3 + j] = i64x2_shuffle::<1, 0>(v, v);
            }
        }
        for i in 0..N {
            let mut av = [f64x2_splat(0.0); 3];
            for (k, avk) in av.iter_mut().enumerate().take(N) {
                *avk = simd_c64::load(&a[k * 3 + i]);
            }
            for j in 0..N {
                let mut p1 = f64x2_splat(0.0);
                let mut p2 = f64x2_splat(0.0);
                for (k, &avk) in av.iter().enumerate().take(N) {
                    simd_c64::mac_ab(avk, bv[k * 3 + j], bsw[k * 3 + j], &mut p1, &mut p2);
                }
                simd_c64::store(&mut r[i * 3 + j], simd_c64::finish_conj_a(p1, p2));
            }
        }
        r
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut r = [c(0.0, 0.0); 9];
        for i in 0..N {
            for j in 0..N {
                let mut s = c(0.0, 0.0);
                for k in 0..N {
                    s += a[k * 3 + i].conj() * b[k * 3 + j];
                }
                r[i * 3 + j] = s;
            }
        }
        r
    }
}

#[inline]
fn mul_dag_n<const N: usize>(a: &[C; 9], b: &[C; 9]) -> [C; 9] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut r = [c(0.0, 0.0); 9];
        let mut av = [f64x2_splat(0.0); 9];
        let mut asw = [f64x2_splat(0.0); 9];
        for i in 0..N {
            for k in 0..N {
                let v = simd_c64::load(&a[i * 3 + k]);
                av[i * 3 + k] = v;
                asw[i * 3 + k] = i64x2_shuffle::<1, 0>(v, v);
            }
        }
        for j in 0..N {
            let mut bv = [f64x2_splat(0.0); 3];
            for (k, bvk) in bv.iter_mut().enumerate().take(N) {
                *bvk = simd_c64::load(&b[j * 3 + k]);
            }
            for i in 0..N {
                let mut p1 = f64x2_splat(0.0);
                let mut p2 = f64x2_splat(0.0);
                for (k, &bvk) in bv.iter().enumerate().take(N) {
                    simd_c64::mac_ab(bvk, av[i * 3 + k], asw[i * 3 + k], &mut p1, &mut p2);
                }
                simd_c64::store(&mut r[i * 3 + j], simd_c64::finish_conj_a(p1, p2));
            }
        }
        r
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut r = [c(0.0, 0.0); 9];
        for i in 0..N {
            for j in 0..N {
                let mut s = c(0.0, 0.0);
                for k in 0..N {
                    s += a[i * 3 + k] * b[j * 3 + k].conj();
                }
                r[i * 3 + j] = s;
            }
        }
        r
    }
}

#[inline(always)]
fn apply_n<const N: usize>(a: &[C; 9], v: &[C; 3]) -> [C; 3] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut r = [c(0.0, 0.0); 3];
        let mut vv = [f64x2_splat(0.0); 3];
        let mut vsw = [f64x2_splat(0.0); 3];
        for j in 0..N {
            let x = simd_c64::load(&v[j]);
            vv[j] = x;
            vsw[j] = i64x2_shuffle::<1, 0>(x, x);
        }
        for (i, ri) in r.iter_mut().enumerate().take(N) {
            let mut p1 = f64x2_splat(0.0);
            let mut p2 = f64x2_splat(0.0);
            for j in 0..N {
                simd_c64::mac_ab(simd_c64::load(&a[i * 3 + j]), vv[j], vsw[j], &mut p1, &mut p2);
            }
            simd_c64::store(ri, simd_c64::finish_ab(p1, p2));
        }
        r
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut r = [c(0.0, 0.0); 3];
        for (i, ri) in r.iter_mut().enumerate().take(N) {
            let mut s = c(0.0, 0.0);
            for (j, &vj) in v.iter().enumerate().take(N) {
                s += a[i * 3 + j] * vj;
            }
            *ri = s;
        }
        r
    }
}

#[inline(always)]
fn apply_dag_n<const N: usize>(a: &[C; 9], v: &[C; 3]) -> [C; 3] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut r = [c(0.0, 0.0); 3];
        let mut vv = [f64x2_splat(0.0); 3];
        let mut vsw = [f64x2_splat(0.0); 3];
        for j in 0..N {
            let x = simd_c64::load(&v[j]);
            vv[j] = x;
            vsw[j] = i64x2_shuffle::<1, 0>(x, x);
        }
        for (i, ri) in r.iter_mut().enumerate().take(N) {
            let mut p1 = f64x2_splat(0.0);
            let mut p2 = f64x2_splat(0.0);
            for j in 0..N {
                simd_c64::mac_ab(simd_c64::load(&a[j * 3 + i]), vv[j], vsw[j], &mut p1, &mut p2);
            }
            simd_c64::store(ri, simd_c64::finish_conj_a(p1, p2));
        }
        r
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut r = [c(0.0, 0.0); 3];
        for (i, ri) in r.iter_mut().enumerate().take(N) {
            let mut s = c(0.0, 0.0);
            for (j, &vj) in v.iter().enumerate().take(N) {
                s += a[j * 3 + i].conj() * vj;
            }
            *ri = s;
        }
        r
    }
}

#[inline(always)]
fn load_n<const N: usize>(src: &[f64]) -> [C; 9] {
    let src = &src[..2 * N * N];
    let mut a = [c(0.0, 0.0); 9];
    for i in 0..N {
        for j in 0..N {
            let o = 2 * (i * N + j);
            a[i * 3 + j] = c(src[o], src[o + 1]);
        }
    }
    a
}

#[inline(always)]
fn store_n<const N: usize>(a: &[C; 9], dst: &mut [f64]) {
    let dst = &mut dst[..2 * N * N];
    for i in 0..N {
        for j in 0..N {
            let o = 2 * (i * N + j);
            dst[o] = a[i * 3 + j].re;
            dst[o + 1] = a[i * 3 + j].im;
        }
    }
}

impl Mat {
    pub fn zero(n: usize) -> Self {
        debug_assert!(n <= 3, "Mat solo soporta n <= 3, recibido {n}");
        Mat { n: n.min(3), a: [c(0.0, 0.0); 9] }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Mat::zero(n);
        for i in 0..m.n {
            m.a[i * 3 + i] = c(1.0, 0.0);
        }
        m
    }

    #[inline(always)]
    pub fn get(&self, i: usize, j: usize) -> C {
        self.a[i * 3 + j]
    }

    #[inline(always)]
    pub fn set(&mut self, i: usize, j: usize, v: C) {
        self.a[i * 3 + j] = v;
    }

    #[inline(always)]
    pub fn mul(&self, o: &Mat) -> Mat {
        let a = match self.n {
            1 => {
                let mut r = [c(0.0, 0.0); 9];
                r[0] = self.a[0] * o.a[0];
                r
            }
            2 => mul_n::<2>(&self.a, &o.a),
            3 => mul_n::<3>(&self.a, &o.a),
            _ => [c(0.0, 0.0); 9],
        };
        Mat { n: self.n, a }
    }

    /// self† · o
    #[inline(always)]
    pub fn dag_mul(&self, o: &Mat) -> Mat {
        let a = match self.n {
            1 => {
                let mut r = [c(0.0, 0.0); 9];
                r[0] = self.a[0].conj() * o.a[0];
                r
            }
            2 => dag_mul_n::<2>(&self.a, &o.a),
            3 => dag_mul_n::<3>(&self.a, &o.a),
            _ => [c(0.0, 0.0); 9],
        };
        Mat { n: self.n, a }
    }

    /// self · o†
    #[inline(always)]
    pub fn mul_dag(&self, o: &Mat) -> Mat {
        let a = match self.n {
            1 => {
                let mut r = [c(0.0, 0.0); 9];
                r[0] = self.a[0] * o.a[0].conj();
                r
            }
            2 => mul_dag_n::<2>(&self.a, &o.a),
            3 => mul_dag_n::<3>(&self.a, &o.a),
            _ => [c(0.0, 0.0); 9],
        };
        Mat { n: self.n, a }
    }

    pub fn trace(&self) -> C {
        let mut s = c(0.0, 0.0);
        for i in 0..self.n {
            s += self.a[i * 3 + i];
        }
        s
    }

    #[inline(always)]
    pub fn add(&self, o: &Mat) -> Mat {
        let mut r = *self;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            for i in 0..9 {
                let s = f64x2_add(simd_c64::load(&self.a[i]), simd_c64::load(&o.a[i]));
                simd_c64::store(&mut r.a[i], s);
            }
            r
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for i in 0..9 {
                r.a[i] += o.a[i];
            }
            r
        }
    }

    pub fn scale(&self, s: C) -> Mat {
        let mut r = *self;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let sv = simd_c64::load(&s);
            for i in 0..9 {
                simd_c64::store(&mut r.a[i], simd_c64::cmul(simd_c64::load(&self.a[i]), sv));
            }
            r
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for i in 0..9 {
                r.a[i] *= s;
            }
            r
        }
    }

    /// Lee una matriz de un búfer f64 [re, im] por entradas (fila mayor N×N).
    #[inline(always)]
    pub fn load(n: usize, src: &[f64]) -> Mat {
        let a = match n {
            1 if src.len() >= 2 => {
                let mut r = [c(0.0, 0.0); 9];
                r[0] = c(src[0], src[1]);
                r
            }
            2 => load_n::<2>(src),
            3 => load_n::<3>(src),
            _ => [c(0.0, 0.0); 9],
        };
        Mat { n: n.min(3), a }
    }

    #[inline(always)]
    pub fn store(&self, dst: &mut [f64]) {
        match self.n {
            1 if dst.len() >= 2 => {
                dst[0] = self.a[0].re;
                dst[1] = self.a[0].im;
            }
            2 => store_n::<2>(&self.a, dst),
            3 => store_n::<3>(&self.a, dst),
            _ => {}
        }
    }

    /// Reunitariza (vía cuaternión en SU(2) o Gram–Schmidt por filas en SU(3)) y fija det = 1.
    pub fn reunitarize(&mut self) {
        let n = self.n;
        if n == 0 {
            return;
        }
        if n == 2 {
            // Fast path SU(2) vía proyección directa a cuaternión unitario
            let mut q = [
                0.5 * (self.a[0].re + self.a[4].re),
                0.5 * (self.a[1].im + self.a[3].im),
                0.5 * (self.a[1].re - self.a[3].re),
                0.5 * (self.a[0].im - self.a[4].im),
            ];
            quat_reunitarize(&mut q);
            self.a[0] = c(q[0], q[3]);
            self.a[1] = c(q[2], q[1]);
            self.a[3] = c(-q[2], q[1]);
            self.a[4] = c(q[0], -q[3]);
            return;
        }
        for i in 0..n {
            // Reescalar la fila antes de sumar cuadrados para evitar desbordamiento/subdesbordamiento y aislar NaN/Inf.
            let mut row_scale = 0.0f64;
            let mut row_finite = true;
            for j in 0..n {
                let z = self.a[i * 3 + j];
                if !z.re.is_finite() || !z.im.is_finite() {
                    row_finite = false;
                    break;
                }
                row_scale = row_scale.max(z.re.abs()).max(z.im.abs());
            }
            if !row_finite || !row_scale.is_finite() || row_scale == 0.0 {
                for j in 0..n {
                    self.a[i * 3 + j] = c(0.0, 0.0);
                }
            } else {
                let inv_s = 1.0 / row_scale;
                for j in 0..n {
                    self.a[i * 3 + j] *= inv_s;
                }
            }
            for k in 0..i {
                let mut d = c(0.0, 0.0);
                for j in 0..n {
                    d += self.a[k * 3 + j].conj() * self.a[i * 3 + j];
                }
                for j in 0..n {
                    let v = self.a[k * 3 + j] * d;
                    self.a[i * 3 + j] -= v;
                }
            }
            let mut nn = 0.0;
            for j in 0..n {
                nn += self.a[i * 3 + j].norm_sqr();
            }
            if nn.is_finite() && nn > 1e-300 {
                let inv = 1.0 / nn.sqrt();
                for j in 0..n {
                    self.a[i * 3 + j] *= inv;
                }
            } else {
                let mut fixed = false;
                for basis in 0..n {
                    for j in 0..n {
                        self.a[i * 3 + j] = if j == basis { c(1.0, 0.0) } else { c(0.0, 0.0) };
                    }
                    for k in 0..i {
                        let mut d = c(0.0, 0.0);
                        for j in 0..n {
                            d += self.a[k * 3 + j].conj() * self.a[i * 3 + j];
                        }
                        for j in 0..n {
                            let v = self.a[k * 3 + j] * d;
                            self.a[i * 3 + j] -= v;
                        }
                    }
                    let mut bn = 0.0;
                    for j in 0..n {
                        bn += self.a[i * 3 + j].norm_sqr();
                    }
                    if bn.is_finite() && bn > 1e-300 {
                        let inv = 1.0 / bn.sqrt();
                        for j in 0..n {
                            self.a[i * 3 + j] *= inv;
                        }
                        fixed = true;
                        break;
                    }
                }
                if !fixed {
                    for j in 0..n {
                        self.a[i * 3 + j] = if j == i { c(1.0, 0.0) } else { c(0.0, 0.0) };
                    }
                }
            }
        }
        let det = self.det();
        let dn2 = det.norm_sqr();
        if det.re.is_finite() && det.im.is_finite() && dn2.is_finite() && dn2 > 1e-300 {
            let ph = C::from_polar(1.0, -det.arg() / n as f64);
            for v in &mut self.a {
                *v *= ph;
            }
        } else {
            *self = Mat::identity(n);
        }
    }

    pub fn det(&self) -> C {
        match self.n {
            1 => self.a[0],
            2 => self.get(0, 0) * self.get(1, 1) - self.get(0, 1) * self.get(1, 0),
            3 => {
                let a = |i, j| self.get(i, j);
                a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1))
                    - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
                    + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0))
            }
            _ => c(1.0, 0.0),
        }
    }

    /// U·ψ para un vector de color.
    #[inline(always)]
    pub fn apply(&self, v: &[C; 3]) -> [C; 3] {
        match self.n {
            1 => [self.a[0] * v[0], c(0.0, 0.0), c(0.0, 0.0)],
            2 => apply_n::<2>(&self.a, v),
            3 => apply_n::<3>(&self.a, v),
            _ => [c(0.0, 0.0); 3],
        }
    }

    /// U†·ψ
    #[inline(always)]
    pub fn apply_dag(&self, v: &[C; 3]) -> [C; 3] {
        match self.n {
            1 => [self.a[0].conj() * v[0], c(0.0, 0.0), c(0.0, 0.0)],
            2 => apply_dag_n::<2>(&self.a, v),
            3 => apply_dag_n::<3>(&self.a, v),
            _ => [c(0.0, 0.0); 3],
        }
    }
}

/// Generadores T^c del álgebra (N² − 1 matrices).
pub struct Algebra {
    pub n: usize,
    pub ng: usize,
    pub t: Vec<Mat>,
    /// Entradas no nulas (i, j, T^c_ij) de cada generador.
    pub sparse: Vec<Vec<(usize, usize, C)>>,
}

impl Algebra {
    pub fn new(n: usize) -> Self {
        let mut t = Vec::new();
        if n == 2 {
            let mut s1 = Mat::zero(2);
            s1.set(0, 1, c(0.5, 0.0));
            s1.set(1, 0, c(0.5, 0.0));
            let mut s2 = Mat::zero(2);
            s2.set(0, 1, c(0.0, -0.5));
            s2.set(1, 0, c(0.0, 0.5));
            let mut s3 = Mat::zero(2);
            s3.set(0, 0, c(0.5, 0.0));
            s3.set(1, 1, c(-0.5, 0.0));
            t = vec![s1, s2, s3];
        } else if n == 3 {
            let h = 0.5;
            let mut l = vec![Mat::zero(3); 8];
            l[0].set(0, 1, c(h, 0.0));
            l[0].set(1, 0, c(h, 0.0));
            l[1].set(0, 1, c(0.0, -h));
            l[1].set(1, 0, c(0.0, h));
            l[2].set(0, 0, c(h, 0.0));
            l[2].set(1, 1, c(-h, 0.0));
            l[3].set(0, 2, c(h, 0.0));
            l[3].set(2, 0, c(h, 0.0));
            l[4].set(0, 2, c(0.0, -h));
            l[4].set(2, 0, c(0.0, h));
            l[5].set(1, 2, c(h, 0.0));
            l[5].set(2, 1, c(h, 0.0));
            l[6].set(1, 2, c(0.0, -h));
            l[6].set(2, 1, c(0.0, h));
            let s = h / 3f64.sqrt();
            l[7].set(0, 0, c(s, 0.0));
            l[7].set(1, 1, c(s, 0.0));
            l[7].set(2, 2, c(-2.0 * s, 0.0));
            t = l;
        }
        let ng = t.len();
        let sparse = t
            .iter()
            .map(|m| {
                let mut v = Vec::new();
                for i in 0..n.min(3) {
                    for j in 0..n.min(3) {
                        let x = m.get(i, j);
                        if x.norm_sqr() > 0.0 {
                            v.push((i, j, x));
                        }
                    }
                }
                v
            })
            .collect();
        Algebra { n: n.min(3), ng, t, sparse }
    }

    /// Tr(T^c·M) = Σ_ij T^c_ij·M_ji.
    #[inline(always)]
    pub fn tr_t(&self, cc: usize, m: &Mat) -> C {
        let mut s = c(0.0, 0.0);
        for &(i, j, x) in &self.sparse[cc] {
            s += x * m.a[j * 3 + i];
        }
        s
    }

    /// X = Σ_c θ^c·T^c (hermítica, de traza nula).
    pub fn combine(&self, theta: &[f64]) -> Mat {
        let mut m = Mat::zero(self.n);
        for (cc, &th) in theta.iter().enumerate().take(self.ng) {
            if th == 0.0 {
                continue;
            }
            for &(i, j, x) in &self.sparse[cc] {
                m.a[i * 3 + j] += x * th;
            }
        }
        m
    }

    /// Componentes X^c = 2·Re Tr(T^c·X).
    pub fn components(&self, x: &Mat, out: &mut [f64]) {
        for (cc, dst) in out.iter_mut().enumerate().take(self.ng) {
            *dst = 2.0 * self.tr_t(cc, x).re;
        }
    }

    /// Im Tr(T^c·M) para todos los c (la fuerza de Wilson).
    #[inline(always)]
    pub fn im_tr(&self, m: &Mat, out: &mut [f64]) {
        for (cc, dst) in out.iter_mut().enumerate().take(self.ng) {
            *dst = self.tr_t(cc, m).im;
        }
    }

    /// Componente individual ρ^c = ψ†·T^c·ψ sin evaluar los otros `ng - 1` generadores.
    #[inline]
    pub fn charge_component(&self, v: &[C; 3], cc: usize) -> f64 {
        let mut s = 0.0;
        for &(i, j, x) in &self.sparse[cc] {
            s += (v[i].conj() * x * v[j]).re;
        }
        s
    }

    /// ψ†·T^c·ψ = Σ_ij conj(ψ_i)·T^c_ij·ψ_j para un vector de color.
    #[inline(always)]
    pub fn charge(&self, v: &[C; 3], out: &mut [f64]) {
        for (cc, dst) in out.iter_mut().enumerate().take(self.ng) {
            *dst = self.charge_component(v, cc);
        }
    }

    /// exp(−i·Σθ^c·T^c), exacta (delegando SU(2) al cuaternión escalado `quat_exp_minus_i`).
    pub fn exp_minus_i(&self, theta: &[f64]) -> Mat {
        if self.n == 2 {
            let [cs, ax, ay, az] = quat_exp_minus_i(theta);
            let mut m = Mat::zero(2);
            m.set(0, 0, c(cs, az));
            m.set(1, 1, c(cs, -az));
            m.set(0, 1, c(ay, ax));
            m.set(1, 0, c(-ay, ax));
            return m;
        }
        if self.n != 3 {
            return Mat::identity(self.n);
        }
        let q = self.combine(theta).scale(c(-1.0, 0.0));
        exp_i_hermitian3(&q)
    }
}

/// exp(iQ) para Q hermítica de traza nula 3×3 (fórmula de Morningstar y Peardon con
/// escalado y cuadratura para normas grandes y respaldo seguro ante entradas no finitas).
pub fn exp_i_hermitian3(q: &Mat) -> Mat {
    let mut max_abs = 0.0f64;
    for &z in &q.a {
        if !z.re.is_finite() || !z.im.is_finite() {
            return Mat::identity(3);
        }
        max_abs = max_abs.max(z.re.abs()).max(z.im.abs());
    }
    if max_abs == 0.0 {
        return Mat::identity(3);
    }
    if max_abs > 4.0 {
        let s = (max_abs / 4.0).log2().ceil().max(1.0) as i32;
        let scaled = q.scale(c(2.0_f64.powi(-s), 0.0));
        let mut u = exp_i_hermitian3_bounded(&scaled);
        for _ in 0..s {
            u = u.mul(&u);
        }
        if s > 8 {
            u.reunitarize();
        }
        return u;
    }
    exp_i_hermitian3_bounded(q)
}

fn exp_i_hermitian3_bounded(q: &Mat) -> Mat {
    let q2 = q.mul(q);
    let c0_raw = q.det().re;
    let c1 = 0.5 * q2.trace().re;
    if !c0_raw.is_finite() || !c1.is_finite() || c1 < 1e-30 {
        let mut m = Mat::identity(3);
        for i in 0..9 {
            m.a[i] += q.a[i] * c(0.0, 1.0) - q2.a[i] * 0.5;
        }
        return m;
    }
    let neg = c0_raw < 0.0;
    let c0 = c0_raw.abs();
    let c13 = c1 / 3.0;
    let sq13 = c13.sqrt();
    let c0max = 2.0 * c13 * sq13;
    let ratio = (c0 / c0max).clamp(-1.0, 1.0);
    let th = ratio.acos();
    let (s3, c3) = (th / 3.0).sin_cos();
    let u = sq13 * c3;
    let w = c1.sqrt() * s3;
    let (sw, cw) = w.sin_cos();
    let xi0 = if w.abs() < 0.05 {
        let w2 = w * w;
        1.0 - w2 / 6.0 * (1.0 - w2 / 20.0 * (1.0 - w2 / 42.0))
    } else {
        sw / w
    };
    let (su, cu) = u.sin_cos();
    let emiu = c(cu, -su);
    let e2iu = c(cu * cu - su * su, 2.0 * su * cu);
    let h0 = e2iu * (u * u - w * w) + emiu * c(8.0 * u * u * cw, 2.0 * u * (3.0 * u * u + w * w) * xi0);
    let h1 = e2iu * (2.0 * u) - emiu * c(2.0 * u * cw, -(3.0 * u * u - w * w) * xi0);
    let h2 = e2iu - emiu * c(cw, 3.0 * u * xi0);
    let den = 9.0 * u * u - w * w;
    if !den.is_finite() || den.abs() < 1e-300 {
        return Mat::identity(3);
    }
    let (mut f0, mut f1, mut f2) = (h0 / den, h1 / den, h2 / den);
    if neg {
        f0 = f0.conj();
        f1 = -f1.conj();
        f2 = f2.conj();
    }
    let mut m = Mat::identity(3).scale(f0);
    for i in 0..9 {
        m.a[i] += q.a[i] * f1 + q2.a[i] * f2;
    }
    m
}

/// Vector de color unitario de la base: e_colour.
pub fn basis_colour(n: usize, colour: usize) -> [C; 3] {
    let mut v = [c(0.0, 0.0); 3];
    v[colour.min(n.saturating_sub(1)).min(2)] = c(1.0, 0.0);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exp_series(alg: &Algebra, theta: &[f64]) -> Mat {
        let x = alg.combine(theta).scale(c(0.0, -1.0));
        let mut term = Mat::identity(alg.n);
        let mut sum = Mat::identity(alg.n);
        for k in 1..40 {
            term = term.mul(&x).scale(c(1.0 / k as f64, 0.0));
            sum = sum.add(&term);
        }
        sum
    }

    #[test]
    fn exponential_exact() {
        let mut rng = crate::rng::SplitMix64::new(3);
        for &n in &[2usize, 3] {
            let alg = Algebra::new(n);
            for _ in 0..200 {
                let theta: Vec<f64> = (0..alg.ng).map(|_| 2.0 * rng.gauss()).collect();
                let a = alg.exp_minus_i(&theta);
                let b = exp_series(&alg, &theta);
                for i in 0..9 {
                    assert!((a.a[i] - b.a[i]).norm() < 1e-10, "N = {n}");
                }
                assert!((a.det() - c(1.0, 0.0)).norm() < 1e-10);
            }
            for p in 0..alg.ng {
                for q in 0..alg.ng {
                    let tr = alg.t[p].mul(&alg.t[q]).trace().re;
                    let want = if p == q { 0.5 } else { 0.0 };
                    assert!((tr - want).abs() < 1e-14);
                }
            }
        }
    }
}
