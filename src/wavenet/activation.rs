//! Pointwise activation functions used by WaveNet layers and the gating module.
//!
//! Ported from NeuralAmpModelerCore `NAM/activations.{h,cpp}`. Shared by
//! `layer.rs` (the post-conv activation) and `gating.rs` (primary/secondary).

use crate::error::Error;
use crate::simd::{Madd, Native};

/// The coefficients of NAM Core's `fast_tanh` (`NAM/activations.h`), which is what
/// a file means by `Fasttanh`: see [`fasttanh`]. NAM Core writes them to 15
/// digits, `2.45550750702956`, `0.893229853513558`, `0.821226666969744`,
/// `2.44506634652299` and `0.814642734961073`, as `float` literals. These are the
/// same five `f32` values at the digits an `f32` holds.
const FASTTANH_A: f32 = 2.455_507_5;
const FASTTANH_B: f32 = 0.893_229_84;
const FASTTANH_C: f32 = 0.821_226_66;
const FASTTANH_D: f32 = 2.445_066_5;
const FASTTANH_E: f32 = 0.814_642_7;

/// Pointwise activation applied after the dilated conv + mix-in.
///
/// Each variant is one of the names a `.nam` file gives an activation, which are
/// NAM Core's (`NAM/activations.cpp`) and, `Fasttanh` aside, `torch.nn`'s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Activation {
    Tanh,
    Relu,
    Sigmoid,
    /// LeakyReLU with the given negative slope (`x > 0 ? x : slope*x`).
    LeakyRelu(f32),
    /// `Hardtanh`: `x` clamped to `[-1, 1]`.
    HardTanh,
    /// `Softsign`: `x / (1 + |x|)`.
    Softsign,
    /// `SiLU`, also called swish: `x * sigmoid(x)`.
    Silu,
    /// `Hardswish`: `x * clamp(x + 3, 0, 6) / 6`.
    HardSwish,
    /// `Fasttanh`: NAM Core's rational approximation of `tanh`, as a curve of its
    /// own. See [`fasttanh`].
    FastTanh,
}

impl Activation {
    pub(super) fn from_spec(spec: &crate::model::ActivationSpec) -> Result<Self, Error> {
        use crate::model::ActivationSpec;
        match spec {
            ActivationSpec::Named {
                name,
                negative_slope,
            } => match name.as_str() {
                "Tanh" => Ok(Self::Tanh),
                "ReLU" => Ok(Self::Relu),
                "Sigmoid" => Ok(Self::Sigmoid),
                "LeakyReLU" => Ok(Self::LeakyRelu(negative_slope.unwrap_or(0.01))),
                "Hardtanh" => Ok(Self::HardTanh),
                "Softsign" => Ok(Self::Softsign),
                "SiLU" => Ok(Self::Silu),
                "Hardswish" => Ok(Self::HardSwish),
                "Fasttanh" => Ok(Self::FastTanh),
                other => Err(Error::UnsupportedActivation(other.to_string())),
            },
            ActivationSpec::Unsupported(v) => {
                Err(Error::UnsupportedFeature(format!("activation: {v}")))
            }
        }
    }

    /// `self` applied to one sample: the scalar twin of [`Self::apply_slice`].
    ///
    /// `M` is the multiply-add of the `tanh`/`sigmoid` polynomials.
    #[inline(always)]
    pub(super) fn apply<M: Madd>(self, x: f32) -> f32 {
        match self {
            Self::Tanh => tanh::<M>(x),
            Self::Relu => x.max(0.0),
            Self::Sigmoid => sigmoid::<M>(x),
            Self::LeakyRelu(slope) => {
                if x > 0.0 {
                    x
                } else {
                    slope * x
                }
            }
            Self::HardTanh => hard_tanh(x),
            Self::Softsign => softsign(x),
            Self::Silu => silu::<M>(x),
            Self::HardSwish => hard_swish(x),
            Self::FastTanh => fasttanh(x),
        }
    }

    /// [`Self::apply`] over a slice. The match is outside the loop, so the
    /// loop vectorizes. On an x86-64 CPU with AVX2 it runs the AVX2 build, which
    /// gives the portable bits; under `fma` on a CPU with AVX2 and FMA, the
    /// fused build instead.
    pub(super) fn apply_slice(self, xs: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            #[cfg(feature = "fma")]
            if crate::simd::fused_available() {
                // SAFETY: the CPU reports AVX2 and FMA.
                unsafe { self.apply_slice_avx2_fma(xs) };
                return;
            }
            if super::avx2_available() {
                // SAFETY: the CPU reports AVX2.
                unsafe { self.apply_slice_avx2(xs) };
                return;
            }
        }
        self.apply_slice_with::<Native>(xs);
    }

    /// [`Self::apply_slice`] compiled with AVX2 enabled.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_slice_avx2(self, xs: &mut [f32]) {
        self.apply_slice_with::<crate::simd::Unfused>(xs);
    }

    /// [`Self::apply_slice`] compiled with AVX2 and FMA enabled, fused.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and FMA.
    #[cfg(all(target_arch = "x86_64", feature = "fma"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_slice_avx2_fma(self, xs: &mut [f32]) {
        self.apply_slice_with::<crate::simd::Fused>(xs);
    }

    /// Calls `f(i, self.apply(xs[i]))` for every `i`. The match is outside
    /// the loop, so each arm is its own loop and vectorizes.
    #[inline(always)]
    pub(super) fn for_each_applied<M: Madd>(self, xs: &[f32], mut f: impl FnMut(usize, f32)) {
        match self {
            Self::Tanh => xs.iter().enumerate().for_each(|(i, &x)| f(i, tanh::<M>(x))),
            Self::Relu => xs.iter().enumerate().for_each(|(i, &x)| f(i, x.max(0.0))),
            Self::Sigmoid => xs
                .iter()
                .enumerate()
                .for_each(|(i, &x)| f(i, sigmoid::<M>(x))),
            Self::LeakyRelu(slope) => xs
                .iter()
                .enumerate()
                .for_each(|(i, &x)| f(i, if x > 0.0 { x } else { slope * x })),
            Self::HardTanh => xs.iter().enumerate().for_each(|(i, &x)| f(i, hard_tanh(x))),
            Self::Softsign => xs.iter().enumerate().for_each(|(i, &x)| f(i, softsign(x))),
            Self::Silu => xs.iter().enumerate().for_each(|(i, &x)| f(i, silu::<M>(x))),
            Self::HardSwish => xs
                .iter()
                .enumerate()
                .for_each(|(i, &x)| f(i, hard_swish(x))),
            Self::FastTanh => xs.iter().enumerate().for_each(|(i, &x)| f(i, fasttanh(x))),
        }
    }

    /// Applies the activation from `xs` into `out`. Separate source and
    /// destination, so a caller need not copy first; the match is outside
    /// the loop, so it vectorizes.
    #[inline(always)]
    pub(super) fn apply_slice_into<M: Madd>(self, xs: &[f32], out: &mut [f32]) {
        match self {
            Self::Tanh => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = tanh::<M>(x)),
            Self::Relu => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = x.max(0.0)),
            Self::Sigmoid => out
                .iter_mut()
                .zip(xs)
                .for_each(|(o, &x)| *o = sigmoid::<M>(x)),
            Self::LeakyRelu(slope) => out
                .iter_mut()
                .zip(xs)
                .for_each(|(o, &x)| *o = if x > 0.0 { x } else { slope * x }),
            Self::HardTanh => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = hard_tanh(x)),
            Self::Softsign => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = softsign(x)),
            Self::Silu => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = silu::<M>(x)),
            Self::HardSwish => out
                .iter_mut()
                .zip(xs)
                .for_each(|(o, &x)| *o = hard_swish(x)),
            Self::FastTanh => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = fasttanh(x)),
        }
    }

    /// The body of [`Self::apply_slice`], inlined into each build.
    #[inline(always)]
    pub(super) fn apply_slice_with<M: Madd>(self, xs: &mut [f32]) {
        match self {
            Self::Tanh => xs.iter_mut().for_each(|x| *x = tanh::<M>(*x)),
            Self::Relu => xs.iter_mut().for_each(|x| *x = x.max(0.0)),
            Self::Sigmoid => xs.iter_mut().for_each(|x| *x = sigmoid::<M>(*x)),
            Self::LeakyRelu(slope) => xs
                .iter_mut()
                .for_each(|x| *x = if *x > 0.0 { *x } else { slope * *x }),
            Self::HardTanh => xs.iter_mut().for_each(|x| *x = hard_tanh(*x)),
            Self::Softsign => xs.iter_mut().for_each(|x| *x = softsign(*x)),
            Self::Silu => xs.iter_mut().for_each(|x| *x = silu::<M>(*x)),
            Self::HardSwish => xs.iter_mut().for_each(|x| *x = hard_swish(*x)),
            Self::FastTanh => xs.iter_mut().for_each(|x| *x = fasttanh(*x)),
        }
    }
}

/// `e^y = s * (1 + p)` for `y` in `[-80, 80]`, branch-free so it vectorizes.
///
/// `y = n ln 2 + r` with `|r| <= ln 2 / 2`; `s = 2^n` is built from its
/// exponent bits and `p = e^r - 1` is the Taylor series to `r^7` (error
/// below 1e-8). `ln 2` is split into a short high part and a low part (Cody
/// and Waite's reduction), so `n * LN2_HI` is exact and `r` keeps its
/// precision.
///
/// Every step has to be rounded to `f32` as it is made. Adding `ROUND` rounds
/// `y * LOG2_E` to an integer only because the sum is rounded to 24 bits, and
/// `s` is read from the bits of that sum, so `n` has to come from the same
/// rounded value. SSE, AVX and NEON arithmetic rounds every step. The x87
/// stack carries intermediates at extended precision, so there `n` can keep
/// its fraction while `s` is built from the rounded sum, and the two disagree:
/// on `i586-unknown-linux-gnu` the [`tanh`] below came out up to 0.17 off. So
/// on 32-bit x86 without SSE2 this function is not compiled, and `tanh` and
/// [`sigmoid`] go through `std` instead.
#[cfg(not(all(target_arch = "x86", not(target_feature = "sse2"))))]
#[inline(always)]
fn exp_parts<M: Madd>(y: f32) -> (f32, f32) {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    // 355/512 has 9 significant bits; LN2_LO is the rest of ln 2.
    const LN2_HI: f32 = 355.0 / 512.0;
    const LN2_LO: f32 = -2.121_944_4e-4;
    // 1.5 * 2^23: adding it rounds to an integer, kept in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let y = y.clamp(-80.0, 80.0);
    let shifted = y * LOG2_E + ROUND;
    let n = shifted - ROUND;
    // The Cody–Waite reduction, `(y - n * LN2_HI) - n * LN2_LO`: negating `n` is
    // exact, so unfused this is that expression bit for bit.
    let r = M::madd(M::madd(y, -n, LN2_HI), -n, LN2_LO);
    let n_bits = shifted.to_bits().wrapping_sub(ROUND.to_bits());
    let s = f32::from_bits(n_bits.wrapping_add(127) << 23);
    let mut p = 1.0 / 5040.0;
    p = M::madd(1.0 / 720.0, p, r);
    p = M::madd(1.0 / 120.0, p, r);
    p = M::madd(1.0 / 24.0, p, r);
    p = M::madd(1.0 / 6.0, p, r);
    p = M::madd(0.5, p, r);
    p = M::madd(1.0, p, r);
    (s, p * r)
}

/// `tanh(x) = (e^2x - 1) / (e^2x + 1)`, through [`exp_parts`], so unlike the
/// libm call it vectorizes. `e^2x - 1` is formed as `(s - 1) + s * p`, which
/// keeps small `x` accurate. About 1e-7 from the exact value, as libm's
/// `tanhf`. The input is clamped at `|x| = 9`, where `tanh` is within 6e-8
/// of 1. NaN stays NaN.
///
/// On 32-bit x86 without SSE2 this is `std`'s `tanh` instead: see [`exp_parts`].
#[cfg(not(all(target_arch = "x86", not(target_feature = "sse2"))))]
#[inline(always)]
pub(crate) fn tanh<M: Madd>(x: f32) -> f32 {
    let a = x.abs();
    let a = if a > 9.0 { 9.0 } else { a };
    let (s, p) = exp_parts::<M>(2.0 * a);
    let expm1 = M::madd(s - 1.0, s, p);
    (expm1 / (expm1 + 2.0)).copysign(x)
}

/// The logistic sigmoid `1 / (1 + e^-x)`, through [`exp_parts`] so it
/// vectorizes too.
///
/// On 32-bit x86 without SSE2 this is built on `std`'s `exp` instead: see
/// [`exp_parts`].
#[cfg(not(all(target_arch = "x86", not(target_feature = "sse2"))))]
#[inline(always)]
pub(crate) fn sigmoid<M: Madd>(x: f32) -> f32 {
    let (s, p) = exp_parts::<M>(-x);
    1.0 / (1.0 + M::madd(s, s, p))
}

/// `tanh` where the arithmetic is x87, which the fast one cannot be built on
/// (see `exp_parts`, compiled on every other target). `std`'s is as close to
/// exact as the fast one, allocates nothing and makes no system call. All it
/// gives up is vectorizing, and x87 has no vector registers to use.
#[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
#[inline(always)]
pub(crate) fn tanh<M: Madd>(x: f32) -> f32 {
    x.tanh()
}

/// The logistic sigmoid `1 / (1 + e^-x)` where the arithmetic is x87, on `std`'s
/// `exp` for the same reason as [`tanh`].
#[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
#[inline(always)]
pub(crate) fn sigmoid<M: Madd>(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `Hardtanh`: `x` clamped to `[-1, 1]`. NaN stays NaN, as in NAM Core.
#[inline(always)]
fn hard_tanh(x: f32) -> f32 {
    x.clamp(-1.0, 1.0)
}

/// `Softsign`: `x / (1 + |x|)`. An infinite `x` gives NaN (`inf / inf`), as in NAM
/// Core.
#[inline(always)]
fn softsign(x: f32) -> f32 {
    x / (1.0 + x.abs())
}

/// `SiLU`, also called swish: `x * sigmoid(x)`, through the [`sigmoid`] above.
///
/// That sigmoid stops shrinking at `e^-80`, about `1.8e-35`, where NAM Core's
/// reaches 0 once `x` is below about -89. So for a large negative `x` this gives
/// `x * 1.8e-35` where NAM Core gives 0. The two are under `2e-15` apart up to
/// `|x| = 1e20`, which no working model produces.
#[inline(always)]
fn silu<M: Madd>(x: f32) -> f32 {
    x * sigmoid::<M>(x)
}

/// `Hardswish`: `x * clamp(x + 3, 0, 6) / 6`, in NAM Core's order of operations.
#[inline(always)]
fn hard_swish(x: f32) -> f32 {
    x * (x + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0)
}

/// `Fasttanh`: NAM Core's `fast_tanh`, a rational approximation of `tanh`,
///
/// ```text
/// x (A + A|x| + (B + C|x|) x^2) / (D + (D + x^2) |x + E x |x||)
/// ```
///
/// in NAM Core's order of operations. It is up to `4.4e-4` from `tanh` on
/// `[-8, 8]` and further beyond, since it tends to `C / E`, about 1.008, and not
/// to 1. That is far outside the parity bounds, so a file that names `Fasttanh`
/// has to get this curve and not the [`tanh`] above. (That one is this crate's own
/// and stays within `APPROX_ERROR_BOUND` of the exact function. It has nothing to
/// do with NAM Core's `enable_fast_tanh` switch either, which swaps this curve in
/// for `Tanh` and which this crate does not have.)
///
/// Past about `|x| = 4.5e9` the numerator and the denominator overflow: the result
/// is infinite, and from about `4.6e9` it is NaN (`inf / inf`), where `tanh`
/// gives 1. NAM Core does the same, and the NaN is kept: an input that large is
/// already a broken model.
#[inline(always)]
fn fasttanh(x: f32) -> f32 {
    let ax = x.abs();
    let x2 = x * x;
    (x * (FASTTANH_A + FASTTANH_A * ax + (FASTTANH_B + FASTTANH_C * ax) * x2))
        / (FASTTANH_D + (FASTTANH_D + x2) * (x + FASTTANH_E * x * ax).abs())
}

/// How far the fast [`tanh`] and [`sigmoid`] may be from the exact functions, at
/// any input. `fast_tanh_and_sigmoid_stay_close_to_f64` holds them to it. A test of
/// anything computed through them has to allow at least this much: a tighter bound
/// passes only for as long as the approximation is closer than it promises to be.
#[cfg(test)]
pub(super) const APPROX_ERROR_BOUND: f64 = 3e-7;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every activation, for the tests that hold the slice paths to [`Activation::apply`].
    const ALL: [Activation; 9] = [
        Activation::Tanh,
        Activation::Relu,
        Activation::Sigmoid,
        Activation::LeakyRelu(0.1),
        Activation::HardTanh,
        Activation::Softsign,
        Activation::Silu,
        Activation::HardSwish,
        Activation::FastTanh,
    ];

    /// The five activations whose curves NAM Core's oracle recorded, with the stem
    /// of each one's fixture files.
    const ORACLED: [(Activation, &str); 5] = [
        (Activation::HardTanh, "hardtanh"),
        (Activation::Softsign, "softsign"),
        (Activation::Silu, "silu"),
        (Activation::HardSwish, "hardswish"),
        (Activation::FastTanh, "fasttanh"),
    ];

    fn fixture_samples(name: &str) -> Vec<f32> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    #[test]
    fn from_spec_resolves_named_activations() {
        use crate::model::ActivationSpec;
        let named = |n: &str| ActivationSpec::Named {
            name: n.into(),
            negative_slope: None,
        };
        assert_eq!(
            Activation::from_spec(&named("Tanh")).unwrap(),
            Activation::Tanh
        );
        assert_eq!(
            Activation::from_spec(&named("ReLU")).unwrap(),
            Activation::Relu
        );
        assert_eq!(
            Activation::from_spec(&named("Sigmoid")).unwrap(),
            Activation::Sigmoid
        );
        assert_eq!(
            Activation::from_spec(&named("LeakyReLU")).unwrap(),
            Activation::LeakyRelu(0.01)
        );
        assert_eq!(
            Activation::from_spec(&ActivationSpec::Named {
                name: "LeakyReLU".into(),
                negative_slope: Some(0.2)
            })
            .unwrap(),
            Activation::LeakyRelu(0.2)
        );
        assert_eq!(
            Activation::from_spec(&named("Hardtanh")).unwrap(),
            Activation::HardTanh
        );
        assert_eq!(
            Activation::from_spec(&named("Softsign")).unwrap(),
            Activation::Softsign
        );
        assert_eq!(
            Activation::from_spec(&named("SiLU")).unwrap(),
            Activation::Silu
        );
        assert_eq!(
            Activation::from_spec(&named("Hardswish")).unwrap(),
            Activation::HardSwish
        );
        assert_eq!(
            Activation::from_spec(&named("Fasttanh")).unwrap(),
            Activation::FastTanh
        );
    }

    #[test]
    fn from_spec_rejects_unknown_and_unsupported() {
        use crate::model::ActivationSpec;
        let bad_name = ActivationSpec::Named {
            name: "NotAnActivation".into(),
            negative_slope: None,
        };
        assert!(matches!(
            Activation::from_spec(&bad_name),
            Err(crate::Error::UnsupportedActivation(_))
        ));
        let list = ActivationSpec::Unsupported(serde_json::json!(["ReLU", "Tanh"]));
        assert!(matches!(
            Activation::from_spec(&list),
            Err(crate::Error::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn leaky_relu_applies_slope() {
        let a = Activation::LeakyRelu(0.01);
        assert_eq!(a.apply::<Native>(2.0), 2.0);
        assert!((a.apply::<Native>(-2.0) - (-0.02)).abs() < 1e-9);
        assert_eq!(a.apply::<Native>(0.0), 0.0);
    }

    #[test]
    fn sigmoid_matches_reference() {
        // sigmoid(0) = 0.5 exactly; the rest within f32 rounding.
        assert_eq!(Activation::Sigmoid.apply::<Native>(0.0), 0.5);
        let want = 1.0_f32 / (1.0 + (-1.5_f32).exp());
        assert!((Activation::Sigmoid.apply::<Native>(1.5) - want).abs() < 1e-6);
    }

    /// The largest error of `tanh` and `sigmoid` against the f64 functions,
    /// over every 1e-4 step of `[-12, 12]`: in the portable arithmetic, and in
    /// the arithmetic the dispatched kernels use on this CPU, which under `fma`
    /// is fused. libm's own `tanhf` is about 1e-7 off.
    #[test]
    fn fast_tanh_and_sigmoid_stay_close_to_f64() {
        // [tanh, sigmoid] by [portable, dispatched].
        let mut errs = [[0.0_f64; 2]; 2];
        for step in -120_000..=120_000 {
            let x = step as f32 * 1e-4;
            let xf = x as f64;
            let want = [xf.tanh(), 1.0 / (1.0 + (-xf).exp())];
            let got = [
                [tanh::<Native>(x), apply_as_dispatched(Activation::Tanh, x)],
                [
                    sigmoid::<Native>(x),
                    apply_as_dispatched(Activation::Sigmoid, x),
                ],
            ];
            for f in 0..2 {
                for arithmetic in 0..2 {
                    let err = (got[f][arithmetic] as f64 - want[f]).abs();
                    errs[f][arithmetic] = errs[f][arithmetic].max(err);
                }
            }
        }
        for (name, by_arithmetic) in ["tanh", "sigmoid"].iter().zip(errs) {
            for (arithmetic, err) in ["portable", "dispatched"].iter().zip(by_arithmetic) {
                assert!(
                    err < APPROX_ERROR_BOUND,
                    "{arithmetic} {name} error {err:e}"
                );
            }
        }
    }

    #[test]
    fn fast_tanh_is_odd_bounded_and_exact_at_zero() {
        assert_eq!(tanh::<Native>(0.0), 0.0);
        for x in [1e-6_f32, 0.3, 1.0, 4.0, 9.0, 1e6, f32::INFINITY] {
            assert_eq!(tanh::<Native>(-x), -tanh::<Native>(x), "odd at {x}");
            assert!(tanh::<Native>(x).abs() <= 1.0, "bounded at {x}");
        }
        assert!((tanh::<Native>(f32::INFINITY) - 1.0).abs() < 1e-6);
        assert!(tanh::<Native>(f32::NAN).is_nan());
        assert!(sigmoid::<Native>(f32::NAN).is_nan());
        // Small inputs keep their relative precision.
        for x in [1e-7_f32, 1e-5, 1e-3] {
            assert!(
                (tanh::<Native>(x) / x - 1.0).abs() < 1e-5,
                "relative at {x}"
            );
        }
    }

    /// `apply` in the arithmetic the dispatched `apply_slice` uses on this CPU.
    /// Outside a `+fma` build `Fused` is a correctly rounded `fmaf` call, so the
    /// same bits as the fused kernel.
    fn apply_as_dispatched(act: Activation, x: f32) -> f32 {
        #[cfg(all(target_arch = "x86_64", feature = "fma"))]
        if crate::simd::fused_available() {
            return act.apply::<crate::simd::Fused>(x);
        }
        act.apply::<Native>(x)
    }

    /// The unfused AVX2 build gives the portable bits, and the fused AVX2 build
    /// the bits of the scalar fused arithmetic, including for the exp-based
    /// functions and inputs past their clamps.
    #[test]
    fn apply_slice_builds_agree_bit_for_bit() {
        let xs: Vec<f32> = (-4000..=4000).map(|i| i as f32 * 0.01).collect();
        for act in ALL {
            let mut portable = xs.clone();
            act.apply_slice_with::<Native>(&mut portable);
            #[cfg(target_arch = "x86_64")]
            if super::super::avx2_available() {
                let mut avx2 = xs.clone();
                // SAFETY: the CPU reports AVX2.
                unsafe { act.apply_slice_avx2(&mut avx2) };
                for (i, (a, b)) in portable.iter().zip(&avx2).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{act:?} at {}", xs[i]);
                }
            }
            let mut dispatched = xs.clone();
            act.apply_slice(&mut dispatched);
            for (&x, &b) in xs.iter().zip(&dispatched) {
                let want = apply_as_dispatched(act, x);
                assert_eq!(want.to_bits(), b.to_bits(), "{act:?} at {x}");
            }
        }
    }

    #[test]
    fn apply_slice_matches_apply() {
        let xs: Vec<f32> = (-40..=40).map(|i| i as f32 * 0.25).collect();
        for act in ALL {
            let mut got = xs.clone();
            act.apply_slice(&mut got);
            for (&x, &g) in xs.iter().zip(&got) {
                assert_eq!(g, apply_as_dispatched(act, x), "{act:?} at {x}");
            }
        }
    }

    #[test]
    fn apply_slice_into_matches_apply() {
        let xs: Vec<f32> = (-40..=40).map(|i| i as f32 * 0.25).collect();
        for act in ALL {
            let mut got = vec![0.0; xs.len()];
            act.apply_slice_into::<Native>(&xs, &mut got);
            for (&x, &g) in xs.iter().zip(&got) {
                assert_eq!(g, act.apply::<Native>(x), "{act:?} at {x}");
            }
        }
    }

    /// NAM Core's own curve for each new activation: `expected_activation_*.json` is
    /// its output for a model that computes nothing but the activation, over every
    /// multiple of 1/128 in `[-8, 8]` (`tests/fixtures/make_activation_fixtures.py`).
    /// Four of the five are a handful of `f32` operations in NAM Core's order, so
    /// they reproduce its values exactly. (Compared as values, not bits: the
    /// fixture's JSON does not keep the sign of a zero.)
    #[test]
    fn hardtanh_softsign_hardswish_and_fasttanh_give_namcore_values_exactly() {
        let xs = fixture_samples("input_activation_sweep.json");
        for (act, stem) in ORACLED {
            if act == Activation::Silu {
                continue;
            }
            let want = fixture_samples(&format!("expected_activation_{stem}.json"));
            assert_eq!(xs.len(), want.len());
            for (&x, &w) in xs.iter().zip(&want) {
                let got = act.apply::<Native>(x);
                assert_eq!(got, w, "{act:?} at {x}");
            }
        }
    }

    /// SiLU goes through this crate's [`sigmoid`], which is within
    /// `APPROX_ERROR_BOUND` of the exact one, and so does not give NAM Core's bits.
    /// It gives NAM Core's values to within that bound scaled by `|x|`, plus a
    /// rounding of the product.
    #[test]
    fn silu_stays_within_the_sigmoid_bound_of_namcore() {
        let xs = fixture_samples("input_activation_sweep.json");
        let want = fixture_samples("expected_activation_silu.json");
        assert_eq!(xs.len(), want.len());
        for (&x, &w) in xs.iter().zip(&want) {
            let got = Activation::Silu.apply::<Native>(x);
            // NAM Core's own `expf` is not exact either: allow it the same bound.
            let limit = 2.0 * APPROX_ERROR_BOUND * f64::from(x.abs()) + f64::from(f32::EPSILON);
            let err = f64::from((got - w).abs());
            assert!(err <= limit, "SiLU at {x}: {got} vs {w}, off by {err:e}");
        }
    }

    /// The sweep the oracle ran has to reach what is particular to each curve: both
    /// corners of the two piecewise activations, and zero.
    #[test]
    fn the_oracled_sweep_covers_the_corners() {
        let xs = fixture_samples("input_activation_sweep.json");
        for corner in [-3.0_f32, -1.0, 0.0, 1.0, 3.0] {
            assert!(xs.contains(&corner), "sweep misses {corner}");
        }
        assert_eq!(xs.first(), Some(&-8.0));
        assert_eq!(xs.last(), Some(&8.0));
    }

    /// NaN stays NaN through every new activation, as it does in NAM Core.
    /// Fasttanh also turns an input large enough to overflow its numerator and
    /// denominator into NaN, and Softsign an infinite one: see [`fasttanh`] and
    /// [`softsign`].
    #[test]
    fn new_activations_keep_nan() {
        for (act, _) in ORACLED {
            assert!(act.apply::<Native>(f32::NAN).is_nan(), "{act:?}");
        }
        assert!(Activation::FastTanh.apply::<Native>(1e20).is_nan());
        assert!(Activation::Softsign.apply::<Native>(f32::INFINITY).is_nan());
    }
}
