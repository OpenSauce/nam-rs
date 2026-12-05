//! Real-time LSTM inference (NAM recurrent architecture).
//!
//! Mirrors the WaveNet runtime's contract: built once from a parsed [`NamModel`]
//! (allocating), then run on the audio thread with zero allocation. State (`h`,`c`)
//! is initialised from the model's **exported** initial hidden/cell vectors — the
//! core burned in over silence — not zeros, matching NAM Core / NeuralAudio.

mod cell;

use cell::LstmCell;

use crate::error::Error;
use crate::model::{LstmConfig, ModelConfig, NamModel, DEFAULT_SAMPLE_RATE};
use crate::reader::Reader;
use crate::simd::{Madd, Native};

/// Which compiled build of the LSTM to run on x86-64.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Build {
    /// The portable build, unfused.
    Portable,
    /// The AVX2 build, unfused: the same bits as `Portable`.
    Avx2,
    /// The AVX2 and FMA build, fused. Chosen only under `fma`.
    Fused,
}

#[cfg(target_arch = "x86_64")]
impl Build {
    /// The best build this CPU can run with the enabled features: `Fused` needs
    /// `fma`, and `--cfg nam_rs_no_fma` rules it out.
    fn detect() -> Self {
        if crate::simd::fused_available() {
            Self::Fused
        } else if crate::wavenet::avx2_available() {
            Self::Avx2
        } else {
            Self::Portable
        }
    }
}

/// A ready-to-run LSTM, all scratch pre-allocated in [`Lstm::new`].
#[derive(Debug)]
pub struct Lstm {
    cells: Vec<LstmCell>,
    /// Head: `Linear(H, 1)` — weight length `H`, scalar bias.
    head_w: Vec<f32>,
    head_b: f32,
    /// Carry buffers for the inter-layer hidden signal (ping-ponged), width `H`.
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    /// The loudness of the model
    pub(crate) loudness: Option<f32>,
    /// The input level of the model in dBu
    pub(crate) input_level_dbu: Option<f32>,
    /// The output level of the model in dBu
    pub(crate) output_level_dbu: Option<f32>,
    /// The expected sample rate of the model
    pub(crate) expected_sample_rate: f64,
    /// Samples of silence [`Lstm::prewarm`] pushes. See [`Lstm::prewarm_samples`].
    prewarm_samples: usize,
    /// Whether [`Lstm::capture_settled`] has run, i.e. whether there is a settled
    /// state for [`Lstm::restore_settled`] to copy back.
    settled_captured: bool,
    /// The builds this model may run. Set from the CPU when the model is built;
    /// tests lower it to compare the builds. Each entry point checks the CPU
    /// again before it trusts it.
    #[cfg(target_arch = "x86_64")]
    kernel_build: Build,
}

impl Lstm {
    /// Build a runnable LSTM from a parsed `.nam`. All allocation happens here.
    ///
    /// This is the raw constructor: the model starts from the initial hidden and cell
    /// state stored in the file and is **not** prewarmed.
    /// [`Model::from_nam`](crate::Model::from_nam) is the one that returns a settled
    /// model, as NAM Core's factory does and its constructors do not. Call
    /// [`Lstm::prewarm`] to settle a model built here.
    pub fn new(model: &NamModel) -> Result<Self, Error> {
        let cfg = match &model.config {
            ModelConfig::Lstm(cfg) => cfg,
            ModelConfig::WaveNet(_)
            | ModelConfig::Linear(_)
            | ModelConfig::Slimmable(_)
            | ModelConfig::Sequential(_) => {
                return Err(Error::UnsupportedArchitecture(model.architecture.clone()))
            }
        };

        // process_sample only feeds a mono sample (`[x]`); multi-dim / "catnet"
        // inputs would panic on the audio thread. Reject at construction, same
        // as WaveNet rejects `in_channels != 1`.
        if cfg.input_size != 1 {
            return Err(Error::UnsupportedFeature(format!(
                "lstm input_size != 1 (got {})",
                cfg.input_size
            )));
        }

        // A layer with no hidden units has no weights, so the weight count below would
        // say nothing about `num_layers`, and `num_layers` sizes an allocation. Such a
        // model computes nothing in any case: its output is the head bias.
        if cfg.hidden_size == 0 {
            return Err(Error::UnsupportedFeature("lstm hidden_size == 0".into()));
        }

        // With `hidden_size >= 1` every layer consumes weights, so once the count
        // matches the file, `num_layers` is bounded by the file's own length.
        let expected = expected_weight_count(cfg)?;
        if expected != model.weights.len() {
            return Err(Error::WeightCountMismatch {
                expected,
                found: model.weights.len(),
            });
        }

        let h = cfg.hidden_size;
        let mut r = Reader::new(&model.weights);
        let mut cells = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            let in_dim = if layer == 0 { cfg.input_size } else { h };
            let w = r.take(4 * h * (in_dim + h));
            let b = r.take(4 * h);
            let h0 = r.take(h);
            let c0 = r.take(h);
            cells.push(LstmCell::new(in_dim, h, w, b, h0, c0));
        }
        let head_w = r.take(h);
        let head_b = r.take(1)[0];
        // Up-front check guarantees `expected == weights.len()`; assert the other half
        // of the invariant — that building consumed exactly `expected`, so the count
        // formula and the consumption order have not drifted apart.
        debug_assert_eq!(
            r.remaining(),
            0,
            "Lstm::new consumed fewer weights than expected_weight_count claimed"
        );

        Ok(Self {
            cells,
            head_w,
            head_b,
            buf_a: vec![0.0; h.max(1)],
            buf_b: vec![0.0; h.max(1)],
            expected_sample_rate: model.expected_sample_rate(),
            // From the rate the file states. One NAM Core takes as unknown, an absent
            // `sample_rate` or `-1`, counts as the default.
            prewarm_samples: prewarm_samples_at(
                model.known_sample_rate().unwrap_or(DEFAULT_SAMPLE_RATE),
            ),
            settled_captured: false,
            loudness: model.loudness(),
            input_level_dbu: model.input_level_dbu(),
            output_level_dbu: model.output_level_dbu(),
            #[cfg(target_arch = "x86_64")]
            kernel_build: Build::detect(),
        })
    }

    /// Process a buffer of mono samples in place. Allocation-free. Uses an AVX2 build
    /// where the CPU has it; the output is bit-identical to [`Lstm::process_sample`].
    pub fn process_buffer(&mut self, io: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        match self.kernel_build {
            #[cfg(feature = "fma")]
            Build::Fused if crate::simd::fused_available() => {
                // SAFETY: the CPU reports AVX2 and FMA.
                unsafe { self.process_buffer_avx2_fma(io) };
                return;
            }
            Build::Avx2 | Build::Fused if crate::wavenet::avx2_available() => {
                // SAFETY: the CPU reports AVX2.
                unsafe { self.process_buffer_avx2(io) };
                return;
            }
            _ => {}
        }
        self.process_buffer_with::<Native>(io);
    }

    /// [`Self::process_buffer`] compiled with AVX2 enabled.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn process_buffer_avx2(&mut self, io: &mut [f32]) {
        self.process_buffer_with::<crate::simd::Unfused>(io);
    }

    /// [`Self::process_buffer`] compiled with AVX2 and FMA enabled, fused.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2 and FMA.
    #[cfg(all(target_arch = "x86_64", feature = "fma"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn process_buffer_avx2_fma(&mut self, io: &mut [f32]) {
        self.process_buffer_with::<crate::simd::Fused>(io);
    }

    #[inline(always)]
    fn process_buffer_with<M: Madd>(&mut self, io: &mut [f32]) {
        for s in io.iter_mut() {
            *s = self.step::<M>(*s);
        }
    }

    /// Process one mono sample. Allocation-free.
    ///
    /// [`Lstm::process_buffer`] is faster on x86-64 with AVX2; on aarch64 both
    /// paths run the same code. The output is bit-identical to
    /// [`Lstm::process_buffer`].
    pub fn process_sample(&mut self, x: f32) -> f32 {
        #[cfg(all(target_arch = "x86_64", feature = "fma"))]
        if self.kernel_build == Build::Fused && crate::simd::fused_available() {
            // SAFETY: the CPU reports AVX2 and FMA.
            return unsafe { self.process_sample_fma(x) };
        }
        self.step::<Native>(x)
    }

    /// [`Self::process_sample`] compiled with FMA enabled, fused: the bits of
    /// [`Self::process_buffer_avx2_fma`].
    ///
    /// # Safety
    ///
    /// The CPU must support FMA.
    #[cfg(all(target_arch = "x86_64", feature = "fma"))]
    #[target_feature(enable = "fma")]
    unsafe fn process_sample_fma(&mut self, x: f32) -> f32 {
        self.step::<crate::simd::Fused>(x)
    }

    #[inline(always)]
    fn step<M: Madd>(&mut self, x: f32) -> f32 {
        if self.cells.is_empty() {
            return self.head_b;
        }
        let h = self.cells[0].hidden_size();
        let x0 = [x];

        let out = self.cells[0].process::<M>(&x0);
        self.buf_a[..h].copy_from_slice(out);

        for i in 1..self.cells.len() {
            let out = self.cells[i].process::<M>(&self.buf_a[..h]);
            self.buf_b[..h].copy_from_slice(out);
            std::mem::swap(&mut self.buf_a, &mut self.buf_b);
        }

        // head: dot(head_w, last hidden) + bias
        let mut y = self.head_b;
        for j in 0..h {
            y += self.head_w[j] * self.buf_a[j];
        }
        y
    }

    /// Reset all recurrent state to the exported initial hidden/cell vectors: the
    /// state [`Lstm::new`] starts from.
    ///
    /// Like `new`, this does not prewarm; follow it with [`Lstm::prewarm`] for a
    /// settled model. (On a [`crate::Model`], [`Model::reset`](crate::Model::reset)
    /// restores the settled state directly.)
    pub fn reset(&mut self) {
        for c in &mut self.cells {
            c.reset();
        }
        self.buf_a.fill(0.0);
        self.buf_b.fill(0.0);
    }

    /// Remember the current recurrent state as the settled state
    /// [`Lstm::restore_settled`] returns to. Allocates; called once by
    /// [`crate::Model`] at construction, after the prewarm.
    pub(crate) fn capture_settled(&mut self) {
        for c in &mut self.cells {
            c.capture_settled();
        }
        self.settled_captured = true;
    }

    /// Return to the state [`Lstm::capture_settled`] saw. Copies only: no allocation,
    /// no forward pass.
    ///
    /// If nothing was ever captured (a raw [`Lstm::new`] wrapped in a [`crate::Model`]
    /// by hand), it gets to the same state the long way instead: reset, then prewarm.
    /// Still allocation-free.
    pub(crate) fn restore_settled(&mut self) {
        if !self.settled_captured {
            self.reset();
            self.prewarm();
            return;
        }
        for c in &mut self.cells {
            c.restore_settled();
        }
        self.buf_a.fill(0.0);
        self.buf_b.fill(0.0);
    }

    /// How many samples of silence [`Lstm::prewarm`] pushes: half a second at the
    /// sample rate the file states, which is NAM Core's rule for an LSTM.
    ///
    /// **A file that states no rate** is where this crate knowingly departs from NAM
    /// Core. A file with no `sample_rate` counts as 48 kHz here, as it does
    /// everywhere else in this crate. For this count, so does one that states `-1`,
    /// NAM Core's value for a rate it does not know. The answer for both is `24000`.
    ///
    /// NAM Core's `GetPrewarmSamples()` is `1` for such a file, and because it pushes
    /// silence a whole buffer at a time, what the model gets is one buffer of the
    /// size the host passed to `Reset`. Its starting state therefore depends on the
    /// host: settled if that buffer is long enough for the model, and only part of
    /// the way there if not. No fixed count can follow that, and a model built here
    /// is never told a buffer size. The half second gives the state NAM Core itself
    /// reaches with a long buffer, so the two match from the first sample there and
    /// differ, over the opening samples, where NAM Core has not settled. The NAM
    /// plugin resets its models with a buffer of 2048 samples at the host's rate,
    /// not the host's block size.
    ///
    /// It shows only on a file whose stored initial state is not already settled,
    /// and the trainer exports a settled one. To reproduce NAM Core at a given
    /// buffer size, build with
    /// [`Model::from_nam_without_prewarm`](crate::Model::from_nam_without_prewarm)
    /// and push one buffer of silence. NAM Core's LSTM keeps its state across a
    /// `Reset`, so to follow a later one push another buffer without resetting.
    ///
    /// The result is always at least `1` and never more than half a second at
    /// 768 kHz, so a nonsensical sample rate in a file cannot make
    /// [`Lstm::prewarm`] run without end.
    pub fn prewarm_samples(&self) -> usize {
        self.prewarm_samples
    }

    /// Settle the recurrent state against silence by pushing
    /// [`Lstm::prewarm_samples`] zeros through the model. See
    /// [`Model::prewarm`](crate::Model::prewarm).
    pub fn prewarm(&mut self) {
        for _ in 0..self.prewarm_samples() {
            self.process_sample(0.0);
        }
    }
}

/// Upper bound on [`Lstm::prewarm_samples`]: half a second at 768 kHz, well above
/// any real audio rate.
const MAX_PREWARM_SAMPLES: usize = 384_000;

/// Half a second at `sample_rate`, held to `1..=MAX_PREWARM_SAMPLES`.
fn prewarm_samples_at(sample_rate: f64) -> usize {
    let samples = 0.5 * sample_rate;
    // Written as a negated `>=` so that NaN lands here too.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(samples >= 1.0) {
        return 1;
    }
    (samples as usize).min(MAX_PREWARM_SAMPLES)
}

/// Number of `f32`s the LSTM `config` implies in the flat weight blob.
///
/// Uses checked arithmetic: an absurd or adversarial config whose dimensions overflow
/// `usize` returns [`Error::ConfigTooLarge`] rather than panicking (debug) or wrapping
/// to a wrong, small count (release).
///
/// The count is worked out in closed form, not by walking the layers: `num_layers`
/// comes straight from the file, and a loop over it would run for as long as the file
/// said to.
fn expected_weight_count(cfg: &LstmConfig) -> Result<usize, Error> {
    let mul = |a: usize, b: usize| a.checked_mul(b).ok_or(Error::ConfigTooLarge);
    let add = |a: usize, b: usize| a.checked_add(b).ok_or(Error::ConfigTooLarge);

    let h = cfg.hidden_size;
    // One layer reading `in_dim` inputs: combined W, bias, h0, c0.
    let layer = |in_dim: usize| -> Result<usize, Error> {
        let w = mul(mul(4, h)?, add(in_dim, h)?)?;
        add(add(w, mul(4, h)?)?, mul(2, h)?)
    };
    let mut total = add(h, 1)?; // head weight + bias
    if cfg.num_layers > 0 {
        // The first layer reads the input; every later one reads the layer below.
        total = add(total, layer(cfg.input_size)?)?;
        total = add(total, mul(cfg.num_layers - 1, layer(h)?)?)?;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NamModel;

    // 1 layer, input_size=1, H=1. Blob order: W(4*1*(1+1)=8), b(4), h0(1), c0(1),
    // head_w(1), head_b(1) = 16 weights.
    // W rows i,f,g,o: i:[1,0] f:[0,0] g:[2,0] o:[0,0]; b=0; h0=c0=0;
    // head_w=[3.0], head_b=0.5.
    const TINY_LSTM: &str = r#"{
        "version": "0.5.4", "architecture": "LSTM",
        "config": { "input_size": 1, "hidden_size": 1, "num_layers": 1 },
        "weights": [1.0,0.0, 0.0,0.0, 2.0,0.0, 0.0,0.0, 0.0,0.0,0.0,0.0, 0.0, 0.0, 3.0, 0.5]
    }"#;

    #[test]
    fn tiny_lstm_matches_hand_computed() {
        let model = NamModel::from_json_str(TINY_LSTM).unwrap();
        let mut net = Lstm::new(&model).unwrap();
        // From the cell test: h after x=0.5 is ~0.220755.
        // y = head_w*h + head_b = 3.0*0.220755 + 0.5 = 1.16227
        let mut buf = [0.5_f32];
        net.process_buffer(&mut buf);
        assert!((buf[0] - 1.1623).abs() < 1e-3, "got {}", buf[0]);
    }

    #[test]
    fn weight_count_mismatch_is_rejected() {
        let bad = TINY_LSTM.replace(", 3.0, 0.5]", ", 3.0]");
        let model = NamModel::from_json_str(&bad).unwrap();
        assert!(matches!(
            Lstm::new(&model),
            Err(crate::Error::WeightCountMismatch { .. })
        ));
    }

    /// A structurally valid config whose dimensions overflow `usize` must return
    /// `ConfigTooLarge`, not panic (debug) or wrap to a wrong count (release).
    ///
    /// The planted `2^32 - 1` still parses into a 32-bit `usize`, so the test holds
    /// on every target: the weight count overflows on 32-bit and 64-bit alike.
    #[test]
    fn absurd_dimensions_error_instead_of_overflowing() {
        let json = TINY_LSTM.replace("\"hidden_size\": 1", "\"hidden_size\": 4294967295");
        let model = NamModel::from_json_str(&json).unwrap();
        assert!(matches!(
            Lstm::new(&model),
            Err(crate::Error::ConfigTooLarge)
        ));
    }

    /// Pins the weight-count invariant: `expected_weight_count` must equal exactly
    /// what `Lstm::new` consumes, across (input_size, hidden_size, num_layers) shapes.
    #[test]
    fn weight_count_matches_consumption_across_shapes() {
        // Only mono input_size=1 is constructible; multi-dim is rejected separately.
        for (input_size, hidden_size, num_layers) in [(1, 1, 1), (1, 8, 1), (1, 4, 2)] {
            let cfg = LstmConfig {
                input_size,
                hidden_size,
                num_layers,
            };
            let n = expected_weight_count(&cfg).unwrap();
            let mk_model = |count: usize| NamModel {
                version: "0".into(),
                architecture: "LSTM".into(),
                config: ModelConfig::Lstm(cfg.clone()),
                weights: vec![0.0; count],
                sample_rate: None,
                metadata: None,
            };
            assert!(Lstm::new(&mk_model(n)).is_ok(), "exact count n={n}");
            assert!(matches!(
                Lstm::new(&mk_model(n - 1)),
                Err(crate::Error::WeightCountMismatch { .. })
            ));
            assert!(matches!(
                Lstm::new(&mk_model(n + 1)),
                Err(crate::Error::WeightCountMismatch { .. })
            ));
        }
        // Formula still defined for input_size>1 (weight layout), but construction refuses.
        let cfg = LstmConfig {
            input_size: 2,
            hidden_size: 3,
            num_layers: 3,
        };
        assert!(expected_weight_count(&cfg).is_ok());
    }

    #[test]
    fn input_size_gt_one_is_unsupported_not_panic() {
        let cfg = LstmConfig {
            input_size: 2,
            hidden_size: 1,
            num_layers: 1,
        };
        let n = expected_weight_count(&cfg).unwrap();
        let model = NamModel {
            version: "0".into(),
            architecture: "LSTM".into(),
            config: ModelConfig::Lstm(cfg),
            weights: vec![0.0; n],
            sample_rate: None,
            metadata: None,
        };
        match Lstm::new(&model) {
            Err(crate::Error::UnsupportedFeature(msg)) => {
                assert!(msg.contains("input_size"), "msg={msg}");
            }
            other => panic!("expected UnsupportedFeature, got {other:?}"),
        }
    }

    #[test]
    fn reset_restores_fresh_output() {
        let model = NamModel::from_json_str(TINY_LSTM).unwrap();
        let mut net = Lstm::new(&model).unwrap();
        let mut warm = [0.3_f32, -0.7, 0.2];
        net.process_buffer(&mut warm);
        net.reset();
        let mut a = [0.5_f32];
        net.process_buffer(&mut a);
        assert!((a[0] - 1.1623).abs() < 1e-3, "got {}", a[0]);
    }

    /// Both builds give the same bits, padded (18, 5) or not (16).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_and_portable_builds_agree_bit_for_bit() {
        if !crate::wavenet::avx2_available() {
            return;
        }
        for hidden in [16_usize, 18, 5] {
            let cfg = LstmConfig {
                input_size: 1,
                hidden_size: hidden,
                num_layers: 2,
            };
            let n = expected_weight_count(&cfg).unwrap();
            let weights: Vec<String> = (0..n)
                .map(|i| format!("{}", ((i * 37 % 23) as f32 - 11.0) * 0.05))
                .collect();
            let json = format!(
                r#"{{"version": "0.5.4", "architecture": "LSTM",
                    "config": {{"input_size": 1, "hidden_size": {hidden}, "num_layers": 2}},
                    "weights": [{}]}}"#,
                weights.join(",")
            );
            let model = NamModel::from_json_str(&json).unwrap();
            let mut portable = Lstm::new(&model).unwrap();
            portable.kernel_build = Build::Portable;
            let mut avx2 = Lstm::new(&model).unwrap();
            avx2.kernel_build = Build::Avx2;
            let mut t = 0;
            for len in [128_usize, 1, 37, 512, 3] {
                let input: Vec<f32> = (t..t + len)
                    .map(|i| 0.8 * (i as f32 * 0.013).sin())
                    .collect();
                let (mut a, mut b) = (input.clone(), input);
                portable.process_buffer(&mut a);
                avx2.process_buffer(&mut b);
                for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "H={hidden} len {len} idx {i}");
                }
                t += len;
            }
        }
    }

    /// `process_buffer` and `process_sample` give the same bits in whatever build
    /// this CPU and these features choose, fused included, padded (18, 5) or not
    /// (16).
    #[test]
    fn buffer_and_sample_agree_bit_for_bit_in_the_chosen_build() {
        for hidden in [16_usize, 18, 5] {
            let cfg = LstmConfig {
                input_size: 1,
                hidden_size: hidden,
                num_layers: 2,
            };
            let n = expected_weight_count(&cfg).unwrap();
            let weights: Vec<String> = (0..n)
                .map(|i| format!("{}", ((i * 37 % 23) as f32 - 11.0) * 0.05))
                .collect();
            let json = format!(
                r#"{{"version": "0.5.4", "architecture": "LSTM",
                    "config": {{"input_size": 1, "hidden_size": {hidden}, "num_layers": 2}},
                    "weights": [{}]}}"#,
                weights.join(",")
            );
            let model = NamModel::from_json_str(&json).unwrap();
            let mut per_sample = Lstm::new(&model).unwrap();
            let mut block = Lstm::new(&model).unwrap();
            let input: Vec<f32> = (0..2000).map(|i| 0.8 * (i as f32 * 0.013).sin()).collect();
            let want: Vec<f32> = input
                .iter()
                .map(|&x| per_sample.process_sample(x))
                .collect();
            let mut got = input;
            for chunk in got.chunks_mut(512) {
                block.process_buffer(chunk);
            }
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "H={hidden} idx {i}");
            }
        }
    }
}
