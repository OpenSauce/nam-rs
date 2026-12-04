//! Arithmetic helpers shared by the vectorized kernels.

/// How a kernel forms `a + w * x`: [`Unfused`] rounds twice, [`Fused`] once.
///
/// The kernels are generic over it, so one body compiles to both. The default
/// path keeps each gate's or output's order and rounding, so the output is
/// bit-identical to the reference builds. The opt-in `neon-fma` and `x86-fma`
/// features trade that bit-identity for a fused multiply-add; the parity tests
/// hold them to the crate's error bounds.
pub(crate) trait Madd: Copy {
    /// `a + w * x`.
    fn madd(a: f32, w: f32, x: f32) -> f32;
}

/// `a + w * x` with two roundings: the default build's arithmetic. Not compiled
/// under `neon-fma` on aarch64, which fuses everywhere.
#[cfg(not(all(target_arch = "aarch64", feature = "neon-fma")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Unfused;

#[cfg(not(all(target_arch = "aarch64", feature = "neon-fma")))]
impl Madd for Unfused {
    #[inline(always)]
    fn madd(a: f32, w: f32, x: f32) -> f32 {
        a + w * x
    }
}

/// `a + w * x` with one rounding, through `mul_add`.
///
/// On x86-64 `mul_add` is an instruction only inside a `+fma` build of an
/// optimised build; anywhere else it is an out-of-line `fmaf` call, as it is in
/// a debug build, where `mul_add` is not inlined. So on x86-64 a kernel is only ever
/// instantiated with `Fused` inside a `#[target_feature(enable = "fma")]`
/// function, reached after the CPU check in `fused_available`. On aarch64 FMA is
/// baseline, and `neon-fma` uses it everywhere. Compiled only under those two
/// features, so the default build cannot reach it.
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon-fma"),
    all(target_arch = "x86_64", feature = "x86-fma"),
))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fused;

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon-fma"),
    all(target_arch = "x86_64", feature = "x86-fma"),
))]
impl Madd for Fused {
    #[inline(always)]
    fn madd(a: f32, w: f32, x: f32) -> f32 {
        w.mul_add(x, a)
    }
}

/// The arithmetic of a path no run-time dispatch chooses: [`Fused`] under
/// `neon-fma` on aarch64, else [`Unfused`]. On x86-64 it is always `Unfused`:
/// `x86-fma` fuses only inside the `+fma` builds, so on a CPU without FMA an
/// `x86-fma` build runs the default build's code.
#[cfg(all(target_arch = "aarch64", feature = "neon-fma"))]
pub(crate) type Native = Fused;
#[cfg(not(all(target_arch = "aarch64", feature = "neon-fma")))]
pub(crate) type Native = Unfused;

/// `a + w * x` in the arithmetic the dispatched kernels use on this CPU: fused
/// where an `x86-fma` build runs its fused builds, else [`Native`]. For oracles
/// of tests that go through a dispatching entry point. `mul_add` outside a
/// `+fma` build is a correctly rounded `fmaf` call, so the same bits.
#[cfg(test)]
pub(crate) fn kernel_madd(a: f32, w: f32, x: f32) -> f32 {
    #[cfg(all(target_arch = "x86_64", feature = "x86-fma"))]
    if crate::wavenet::fused_available() {
        return w.mul_add(x, a);
    }
    Native::madd(a, w, x)
}
