//! Pointwise activation functions used by WaveNet layers and the gating module.
//!
//! Ported from NeuralAmpModelerCore `NAM/activations.{h,cpp}`. Shared by
//! `layer.rs` (the post-conv activation) and `gating.rs` (primary/secondary).

use crate::error::Error;

/// Pointwise activation applied after the dilated conv + mix-in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Activation {
    Tanh,
    Relu,
    Sigmoid,
    /// LeakyReLU with the given negative slope (`x > 0 ? x : slope*x`).
    LeakyRelu(f32),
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
                other => Err(Error::UnsupportedActivation(other.to_string())),
            },
            ActivationSpec::Unsupported(v) => {
                Err(Error::UnsupportedFeature(format!("activation: {v}")))
            }
        }
    }

    #[inline]
    pub(super) fn apply(self, x: f32) -> f32 {
        match self {
            Self::Tanh => tanh(x),
            Self::Relu => x.max(0.0),
            Self::Sigmoid => sigmoid(x),
            Self::LeakyRelu(slope) => {
                if x > 0.0 {
                    x
                } else {
                    slope * x
                }
            }
        }
    }

    /// [`Self::apply`] over a slice. The match is outside the loop, so the
    /// loop vectorizes; on an x86-64 CPU with AVX2 it runs the AVX2 build
    /// (see `avx2_available`), which gives the same bits.
    pub(super) fn apply_slice(self, xs: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if super::avx2_available() {
            // SAFETY: the CPU reports AVX2.
            unsafe { self.apply_slice_avx2(xs) };
            return;
        }
        self.apply_slice_with(xs);
    }

    /// [`Self::apply_slice`] compiled with AVX2 enabled.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_slice_avx2(self, xs: &mut [f32]) {
        self.apply_slice_with(xs);
    }

    /// Calls `f(i, self.apply(xs[i]))` for every `i`. The match is outside
    /// the loop, so each arm is its own loop and vectorizes.
    #[inline(always)]
    pub(super) fn for_each_applied(self, xs: &[f32], mut f: impl FnMut(usize, f32)) {
        match self {
            Self::Tanh => xs.iter().enumerate().for_each(|(i, &x)| f(i, tanh(x))),
            Self::Relu => xs.iter().enumerate().for_each(|(i, &x)| f(i, x.max(0.0))),
            Self::Sigmoid => xs.iter().enumerate().for_each(|(i, &x)| f(i, sigmoid(x))),
            Self::LeakyRelu(slope) => xs
                .iter()
                .enumerate()
                .for_each(|(i, &x)| f(i, if x > 0.0 { x } else { slope * x })),
        }
    }

    /// Applies the activation from `xs` into `out`. Separate source and
    /// destination, so a caller need not copy first; the match is outside
    /// the loop, so it vectorizes.
    #[inline(always)]
    pub(super) fn apply_slice_into(self, xs: &[f32], out: &mut [f32]) {
        match self {
            Self::Tanh => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = tanh(x)),
            Self::Relu => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = x.max(0.0)),
            Self::Sigmoid => out.iter_mut().zip(xs).for_each(|(o, &x)| *o = sigmoid(x)),
            Self::LeakyRelu(slope) => out
                .iter_mut()
                .zip(xs)
                .for_each(|(o, &x)| *o = if x > 0.0 { x } else { slope * x }),
        }
    }

    /// The body of [`Self::apply_slice`], inlined into each build.
    #[inline(always)]
    pub(super) fn apply_slice_with(self, xs: &mut [f32]) {
        match self {
            Self::Tanh => xs.iter_mut().for_each(|x| *x = tanh(*x)),
            Self::Relu => xs.iter_mut().for_each(|x| *x = x.max(0.0)),
            Self::Sigmoid => xs.iter_mut().for_each(|x| *x = sigmoid(*x)),
            Self::LeakyRelu(slope) => xs
                .iter_mut()
                .for_each(|x| *x = if *x > 0.0 { *x } else { slope * *x }),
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
fn exp_parts(y: f32) -> (f32, f32) {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    // 355/512 has 9 significant bits; LN2_LO is the rest of ln 2.
    const LN2_HI: f32 = 355.0 / 512.0;
    const LN2_LO: f32 = -2.121_944_4e-4;
    // 1.5 * 2^23: adding it rounds to an integer, kept in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let y = y.clamp(-80.0, 80.0);
    let shifted = y * LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = (y - n * LN2_HI) - n * LN2_LO;
    let n_bits = shifted.to_bits().wrapping_sub(ROUND.to_bits());
    let s = f32::from_bits(n_bits.wrapping_add(127) << 23);
    let mut p = 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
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
pub(crate) fn tanh(x: f32) -> f32 {
    let a = x.abs();
    let a = if a > 9.0 { 9.0 } else { a };
    let (s, p) = exp_parts(2.0 * a);
    let expm1 = (s - 1.0) + s * p;
    (expm1 / (expm1 + 2.0)).copysign(x)
}

/// The logistic sigmoid `1 / (1 + e^-x)`, through [`exp_parts`] so it
/// vectorizes too.
///
/// On 32-bit x86 without SSE2 this is built on `std`'s `exp` instead: see
/// [`exp_parts`].
#[cfg(not(all(target_arch = "x86", not(target_feature = "sse2"))))]
#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    let (s, p) = exp_parts(-x);
    1.0 / (1.0 + (s + s * p))
}

/// `tanh` where the arithmetic is x87, which the fast one cannot be built on
/// (see `exp_parts`, compiled on every other target). `std`'s is as close to
/// exact as the fast one, allocates nothing and makes no system call. All it
/// gives up is vectorizing, and x87 has no vector registers to use.
#[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
#[inline(always)]
pub(crate) fn tanh(x: f32) -> f32 {
    x.tanh()
}

/// The logistic sigmoid `1 / (1 + e^-x)` where the arithmetic is x87, on `std`'s
/// `exp` for the same reason as [`tanh`].
#[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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
    }

    #[test]
    fn from_spec_rejects_unknown_and_unsupported() {
        use crate::model::ActivationSpec;
        let bad_name = ActivationSpec::Named {
            name: "Softsign".into(),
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
        assert_eq!(a.apply(2.0), 2.0);
        assert!((a.apply(-2.0) - (-0.02)).abs() < 1e-9);
        assert_eq!(a.apply(0.0), 0.0);
    }

    #[test]
    fn sigmoid_matches_reference() {
        // sigmoid(0) = 0.5 exactly; the rest within f32 rounding.
        assert_eq!(Activation::Sigmoid.apply(0.0), 0.5);
        let want = 1.0_f32 / (1.0 + (-1.5_f32).exp());
        assert!((Activation::Sigmoid.apply(1.5) - want).abs() < 1e-6);
    }

    /// The largest error of `tanh` and `sigmoid` against the f64 functions,
    /// over every 1e-4 step of `[-12, 12]`. libm's own `tanhf` is about 1e-7
    /// off.
    #[test]
    fn fast_tanh_and_sigmoid_stay_close_to_f64() {
        let (mut tanh_err, mut sigmoid_err) = (0.0_f64, 0.0_f64);
        for step in -120_000..=120_000 {
            let x = step as f32 * 1e-4;
            let xf = x as f64;
            tanh_err = tanh_err.max((tanh(x) as f64 - xf.tanh()).abs());
            sigmoid_err = sigmoid_err.max((sigmoid(x) as f64 - 1.0 / (1.0 + (-xf).exp())).abs());
        }
        assert!(tanh_err < APPROX_ERROR_BOUND, "tanh error {tanh_err:e}");
        assert!(
            sigmoid_err < APPROX_ERROR_BOUND,
            "sigmoid error {sigmoid_err:e}"
        );
    }

    #[test]
    fn fast_tanh_is_odd_bounded_and_exact_at_zero() {
        assert_eq!(tanh(0.0), 0.0);
        for x in [1e-6_f32, 0.3, 1.0, 4.0, 9.0, 1e6, f32::INFINITY] {
            assert_eq!(tanh(-x), -tanh(x), "odd at {x}");
            assert!(tanh(x).abs() <= 1.0, "bounded at {x}");
        }
        assert!((tanh(f32::INFINITY) - 1.0).abs() < 1e-6);
        assert!(tanh(f32::NAN).is_nan());
        assert!(sigmoid(f32::NAN).is_nan());
        // Small inputs keep their relative precision.
        for x in [1e-7_f32, 1e-5, 1e-3] {
            assert!((tanh(x) / x - 1.0).abs() < 1e-5, "relative at {x}");
        }
    }

    /// The AVX2 build gives the portable bits, including for the exp-based
    /// functions and inputs past their clamps.
    #[test]
    fn apply_slice_builds_agree_bit_for_bit() {
        let xs: Vec<f32> = (-4000..=4000).map(|i| i as f32 * 0.01).collect();
        for act in [
            Activation::Tanh,
            Activation::Relu,
            Activation::Sigmoid,
            Activation::LeakyRelu(0.1),
        ] {
            let mut portable = xs.clone();
            act.apply_slice_with(&mut portable);
            let mut dispatched = xs.clone();
            act.apply_slice(&mut dispatched);
            for (i, (a, b)) in portable.iter().zip(&dispatched).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{act:?} at {}", xs[i]);
            }
        }
    }

    #[test]
    fn apply_slice_matches_apply() {
        let xs: Vec<f32> = (-40..=40).map(|i| i as f32 * 0.25).collect();
        for act in [
            Activation::Tanh,
            Activation::Relu,
            Activation::Sigmoid,
            Activation::LeakyRelu(0.1),
        ] {
            let mut got = xs.clone();
            act.apply_slice(&mut got);
            for (&x, &g) in xs.iter().zip(&got) {
                assert_eq!(g, act.apply(x), "{act:?} at {x}");
            }
        }
    }

    #[test]
    fn apply_slice_into_matches_apply() {
        let xs: Vec<f32> = (-40..=40).map(|i| i as f32 * 0.25).collect();
        for act in [
            Activation::Tanh,
            Activation::Relu,
            Activation::Sigmoid,
            Activation::LeakyRelu(0.1),
        ] {
            let mut got = vec![0.0; xs.len()];
            act.apply_slice_into(&xs, &mut got);
            for (&x, &g) in xs.iter().zip(&got) {
                assert_eq!(g, act.apply(x), "{act:?} at {x}");
            }
        }
    }
}
