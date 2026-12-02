//! Arithmetic helpers shared by the vectorized kernels.

/// `a + w * x`, one rounding on aarch64 with `neon-fma`, two by default.
///
/// The default path keeps each gate's or output's order and rounding, so the
/// output is bit-identical to the reference builds. The opt-in `neon-fma`
/// feature trades that bit-identity for a fused multiply-add; the parity tests
/// hold it to the crate's error bounds.
#[inline(always)]
pub(crate) fn madd(a: f32, w: f32, x: f32) -> f32 {
    #[cfg(all(target_arch = "aarch64", feature = "neon-fma"))]
    let r = w.mul_add(x, a);
    #[cfg(not(all(target_arch = "aarch64", feature = "neon-fma")))]
    let r = a + w * x;
    r
}
