//! PRNG propio con semilla (SplitMix64): sin `rand` ni `getrandom` (§4.1), para que las
//! sopas y los ruidos sean reproducibles bit a bit.

#![cfg_attr(not(feature = "research-batch"), allow(dead_code))]

#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
    spare: Option<f64>,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed ^ 0x6A09_E667_F3BC_C908, spare: None }
    }

    /// Devuelve el estado interno del generador SplitMix64 (sin reserva Box–Muller; solo válido
    /// cuando el punto de captura no intercala `gauss()`).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    #[inline]
    pub fn state(&self) -> u64 {
        self.state
    }

    /// Reconstruye el generador desde un estado serializado por `state()` (limpia la reserva Box–Muller).
    #[inline]
    pub fn from_state(state: u64) -> Self {
        SplitMix64 { state, spare: None }
    }

    /// Captura el estado completo del generador, incluyendo el valor de reserva de Box–Muller.
    #[cfg(test)]
    #[inline]
    pub fn snapshot(&self) -> (u64, Option<f64>) {
        (self.state, self.spare)
    }

    /// Restaura exactamente el generador (estado y reserva Box–Muller) desde `snapshot()`.
    #[cfg(test)]
    #[inline]
    pub fn from_snapshot(state: u64, spare: Option<f64>) -> Self {
        SplitMix64 { state, spare: spare.filter(|v| v.is_finite()) }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Entero uniforme en `[0, upper)` sin sesgo de módulo (método de Lemire con rechazo).
    /// Devuelve `0` si `upper <= 1`.
    #[inline]
    pub fn next_usize_bounded(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let range = upper as u64;
        let mut prod = (self.next_u64() as u128) * (range as u128);
        let mut low = prod as u64;
        if low < range {
            let threshold = range.wrapping_neg() % range;
            while low < threshold {
                prod = (self.next_u64() as u128) * (range as u128);
                low = prod as u64;
            }
        }
        (prod >> 64) as usize
    }

    /// Uniforme en [0, 1).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Normal estándar (Box–Muller con la segunda muestra guardada).
    pub fn gauss(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let mut u1 = self.next_f64();
        while u1 <= 1e-300 {
            u1 = self.next_f64();
        }
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_preserves_box_muller_spare() {
        let mut a = SplitMix64::new(42);
        let _first = a.gauss(); // populates `spare`
        let (st, sp) = a.snapshot();
        assert!(sp.is_some());
        let mut b = SplitMix64::from_snapshot(st, sp);
        for _ in 0..8 {
            assert_eq!(a.gauss().to_bits(), b.gauss().to_bits());
        }
        // Non-finite spare is sanitized to None
        let mut c = SplitMix64::from_snapshot(st, Some(f64::NAN));
        assert!(c.gauss().is_finite());
    }
}
