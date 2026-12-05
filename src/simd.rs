//! Arithmetic helpers shared by the vectorized kernels.

/// How a kernel forms `a + w * x`: [`Unfused`] rounds twice, [`Fused`] once.
///
/// The kernels are generic over it, so one body compiles to both. The default
/// path keeps each gate's or output's order and rounding, so the output is
/// bit-identical to the reference builds. The opt-in `fma` feature trades that
/// bit-identity for a fused multiply-add; the parity tests hold it to the
/// crate's error bounds.
pub(crate) trait Madd: Copy {
    /// `a + w * x`.
    fn madd(a: f32, w: f32, x: f32) -> f32;
}

/// `a + w * x` with two roundings: the default build's arithmetic. Not compiled
/// under `fma` on aarch64, which fuses everywhere.
#[cfg(not(all(target_arch = "aarch64", feature = "fma")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Unfused;

#[cfg(not(all(target_arch = "aarch64", feature = "fma")))]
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
/// a debug build, where `mul_add` is not inlined. So on x86-64 a kernel is only
/// ever instantiated with `Fused` inside a `#[target_feature(enable = "fma")]`
/// function, reached after the CPU check in [`fused_available`]. On aarch64 FMA
/// is baseline, and `fma` uses it everywhere. Compiled only under `fma` on those
/// two targets, so the default build cannot reach it.
#[cfg(all(feature = "fma", any(target_arch = "aarch64", target_arch = "x86_64")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fused;

#[cfg(all(feature = "fma", any(target_arch = "aarch64", target_arch = "x86_64")))]
impl Madd for Fused {
    #[inline(always)]
    fn madd(a: f32, w: f32, x: f32) -> f32 {
        w.mul_add(x, a)
    }
}

/// The arithmetic of a path no run-time dispatch chooses: [`Fused`] under `fma`
/// on aarch64, else [`Unfused`]. On x86-64 it is always `Unfused`: `fma` fuses
/// only inside the `+fma` builds, so on a CPU that lacks AVX2 or FMA an `fma`
/// build runs the default build's code.
#[cfg(all(target_arch = "aarch64", feature = "fma"))]
pub(crate) type Native = Fused;
#[cfg(not(all(target_arch = "aarch64", feature = "fma")))]
pub(crate) type Native = Unfused;

/// `a + w * x` in [`Native`] arithmetic, for the WaveNet conv, which has no
/// fused build on x86-64.
///
/// There the per-sample conv accumulates each output along one serial chain.
/// Unfused, only the add is on that chain; fused, the whole multiply-add is,
/// which measured 11% to 27% slower per sample for little gain in the block
/// path. So `fma` leaves the conv's arithmetic alone on x86-64, and fuses it
/// only on aarch64.
#[inline(always)]
pub(crate) fn madd(a: f32, w: f32, x: f32) -> f32 {
    Native::madd(a, w, x)
}

/// Whether this CPU runs the fused builds: `fma` is enabled and the CPU has
/// both AVX2 and FMA, which are separate CPUID bits. Requiring both keeps the
/// per-sample and the block paths on the same arithmetic, so they still agree
/// bit for bit. Where this is false, an `fma` build runs the default build's
/// unfused kernels. `--cfg nam_rs_no_fma` makes it false on any CPU.
///
/// After the first call this is a cached relaxed load: a predictable branch.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn fused_available() -> bool {
    #[cfg(all(feature = "fma", not(nam_rs_no_fma)))]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(feature = "fma", not(nam_rs_no_fma))))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    /// On a CPU that lacks AVX2 or FMA an `fma` build runs the default build's
    /// kernels, and every other test passes without having run anything fused.
    /// CI sets `NAM_RS_REQUIRE_FMA`, so a runner like that fails here instead.
    /// Without the variable this skips, as the other CPU-dependent tests do.
    #[cfg(all(target_arch = "x86_64", feature = "fma", not(nam_rs_no_fma)))]
    #[test]
    fn fma_reaches_the_fused_builds_where_required() {
        if std::env::var_os("NAM_RS_REQUIRE_FMA").is_none() {
            return;
        }
        assert!(
            super::fused_available(),
            "NAM_RS_REQUIRE_FMA is set, but this CPU lacks AVX2 or FMA: \
             nothing fused would be tested"
        );
    }
}
