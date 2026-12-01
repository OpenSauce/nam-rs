//! The parity bounds, shared by `tests/parity.rs`, `tests/prewarm.rs` and
//! `tests/activations.rs`.
//!
//! Parity is two bounds on the difference from a reference (see "Design contract" in
//! the crate docs):
//!
//! - the error-to-signal ratio is at most [`MAX_ESR`];
//! - no sample is off by more than [`MAX_SAMPLE_ERROR`], scaled by the reference's
//!   peak where that is above 1.
//!
//! Two, because they catch different things. The ESR is steady from model to model
//! (at most `2.5e-12` over 109 real captures), so it is the sensitive one: it
//! notices a forward pass that has drifted a little everywhere. The largest error on
//! a single sample is not steady: rounding differences are amplified where a model's
//! small-signal gain is high, and the odd sample lands near `1e-5`. That bound is
//! loose and is there for a gross error on a few samples, which an energy ratio
//! averages away. Measurements: issue #73.
//!
//! The committed fixtures are also held to a plain `1e-5` per sample by the tests
//! that use them: they peak below 1 and sit far inside it. The exception is the
//! high-gain one (`expected_slimmable_wavenet.json`, peak 61), which no fixed
//! per-sample tolerance fits and which is held to these bounds alone.

// Each test crate uses its own subset of this module.
#![allow(dead_code)]

use std::fmt;

/// Largest error-to-signal ratio allowed: error energy over reference energy.
pub const MAX_ESR: f64 = 1e-10;

/// Largest error allowed on one sample, for a reference that peaks at 1.0 or below.
/// Above that it scales with the peak, since `f32` rounding does.
pub const MAX_SAMPLE_ERROR: f32 = 1e-4;

/// How far an output is from its reference.
pub struct Diff {
    /// Largest absolute error on any one sample.
    pub max_err: f32,
    /// Error energy over reference energy.
    pub esr: f64,
    /// Largest absolute value in the reference.
    pub peak: f32,
}

/// Compare `got` with the reference `want`, sample by sample.
pub fn diff(got: &[f32], want: &[f32]) -> Diff {
    assert_eq!(got.len(), want.len(), "output and reference lengths");
    let (mut max_err, mut peak) = (0.0_f32, 0.0_f32);
    let (mut err_energy, mut ref_energy) = (0.0_f64, 0.0_f64);
    for (&g, &w) in got.iter().zip(want) {
        let e = (g - w).abs();
        // `f32::max` would drop a NaN; keep it, so a NaN output fails the bounds.
        if e > max_err || e.is_nan() {
            max_err = e;
        }
        peak = peak.max(w.abs());
        err_energy += f64::from(e) * f64::from(e);
        ref_energy += f64::from(w) * f64::from(w);
    }
    let esr = if ref_energy > 0.0 {
        err_energy / ref_energy
    } else if err_energy == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    Diff { max_err, esr, peak }
}

/// Panic unless `got` is within both parity bounds of the reference `want`.
pub fn assert_parity(what: &str, got: &[f32], want: &[f32]) -> Diff {
    let diff = diff(got, want);
    assert!(diff.within_bounds(), "{what}: {diff}");
    diff
}

impl Diff {
    /// The per-sample bound for this reference.
    pub fn sample_limit(&self) -> f32 {
        MAX_SAMPLE_ERROR * self.peak.max(1.0)
    }

    /// Whether both parity bounds hold. False for a NaN anywhere.
    pub fn within_bounds(&self) -> bool {
        self.esr <= MAX_ESR && self.max_err <= self.sample_limit()
    }
}

impl fmt::Display for Diff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "max err {:.2e} (limit {:.2e}), ESR {:.2e} (limit {MAX_ESR:.0e}), reference peak {:.3}",
            self.max_err,
            self.sample_limit(),
            self.esr,
            self.peak
        )
    }
}
