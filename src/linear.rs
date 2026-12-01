//! Real-time Linear inference: an impulse response run as a NAM model.
//!
//! A Linear model is a single FIR filter. Each output sample is the file's taps
//! multiplied into the newest `receptive_field` input samples and summed, plus an
//! optional bias. Like the other architectures it is built once from a parsed
//! [`NamModel`] (allocating) and then run on the audio thread with no allocation.
//!
//! The input history and the block being processed share one contiguous buffer, so
//! every output is a plain dot product of two slices. The per-sample entry point is
//! the block one with a block of one sample: both run the same code on the same
//! history, so they are interchangeable mid-stream and agree bit for bit.

use crate::error::Error;
use crate::model::{LinearConfig, ModelConfig, NamModel};

/// Largest block convolved in one go; [`Linear::process_buffer`] splits longer input.
/// It also sizes the spare room after the history, so the history is moved back to
/// the front of its buffer at most once in this many samples.
const MAX_BLOCK: usize = 1024;

/// Products summed side by side by [`dot`]. Sixteen `f32`s are four SSE or NEON
/// registers, or two AVX ones, which is what lets the compiler vectorize the loop.
const LANES: usize = 16;

/// A ready-to-run Linear model: an impulse response, convolved directly with the
/// input. All scratch is pre-allocated in [`Linear::new`].
///
/// # The file
///
/// The config is `receptive_field`, the length of the response in taps, and `bias`.
/// The file's `weights` are the response in causal order, then one bias if `bias`
/// is set: `weights[0]` multiplies the current input sample and `weights[k]` the
/// sample `k` back, so a unit impulse comes out as the weights in file order.
///
/// That is how NAM Core reads the file, and how the Python trainer writes it since
/// its tap-order fix (neural-amp-modeler #697). Trainer releases up to and
/// including 0.13.0 wrote the taps the other way round: a file exported by one of
/// them plays time-reversed in NAM Core, and so it does here. Nothing in the file
/// says which order it is in, since the fix came with no change of file version,
/// so neither loader can tell. To repair such a file, reverse its first
/// `receptive_field` weights and leave the bias last, or export it again with a
/// trainer that has the fix.
///
/// # What is not here
///
/// - **Other channel shapes.** NAM Core also runs a Linear with several inputs or
///   outputs. This crate is mono: anything but one input and one output is refused
///   with [`Error::UnsupportedFeature`].
/// - **Resampling.** NAM Core resamples the response of a top-level Linear, or of
///   one that is a container's active submodel, when the file states its rate and
///   the model is run at another. This crate never resamples a model: feed it audio at
///   [`Model::expected_sample_rate`](crate::Model::expected_sample_rate).
/// - **FFT convolution.** NAM Core switches to a partitioned FFT above 1024 taps.
///   Here every response is convolved directly, which costs one multiply and one add
///   per tap for every sample. The config's `implementation` hint, which picks
///   between the two in NAM Core, is ignored whatever it holds: a file with a value
///   NAM Core does not know loads here, where NAM Core refuses it.
/// - **Loading a `.wav`.** A response comes from a `.nam` file only.
///
/// # State
///
/// The only state is the input history, and silence leaves a zero-filled history as
/// it is. So a Linear is settled from the start, with or without a bias, and has
/// nothing to prewarm: [`Linear::prewarm_samples`] is `0`, as in NAM Core.
#[derive(Debug)]
pub struct Linear {
    /// The response, stored oldest sample first (the file's order reversed), so that
    /// it lines up with a forward slice of [`Self::buf`].
    taps: Vec<f32>,
    /// Added to every output sample; `0.0` when the file has no bias.
    bias: f32,
    /// `[history ++ block]`. The `hist_len` samples before `w` are the newest input;
    /// a block is written at `w` and each output reads `taps.len()` samples ending
    /// at its own input.
    buf: Vec<f32>,
    /// `receptive_field - 1`: how many past samples an output reads.
    hist_len: usize,
    /// Where the next input goes. Always `>= hist_len`.
    w: usize,
    /// The history [`Linear::capture_settled`] saw, when it was not silence: the
    /// `hist_len` samples a model settles with behind another model in a
    /// [`Sequential`](crate::Sequential). Empty when the settled history is
    /// silence, which is every Linear that is not in such a chain.
    settled: Vec<f32>,
    /// The loudness of the model
    pub(crate) loudness: Option<f32>,
    /// The input level of the model in dBu
    pub(crate) input_level_dbu: Option<f32>,
    /// The output level of the model in dBu
    pub(crate) output_level_dbu: Option<f32>,
    /// The expected sample rate of the model
    pub(crate) expected_sample_rate: f64,
}

impl Linear {
    /// Build a runnable Linear model from a parsed `.nam`. All allocation happens
    /// here.
    ///
    /// The model starts from zero-filled history, which for a Linear is the settled
    /// state: there is nothing to prewarm, and [`Model::from_nam`](crate::Model::from_nam)
    /// returns the same model.
    ///
    /// # Errors
    ///
    /// - [`Error::UnsupportedArchitecture`] if the file is not a Linear model.
    /// - [`Error::UnsupportedFeature`] if it has more than one input or output
    ///   channel, or a `receptive_field` of `0`. NAM Core runs the multi-channel
    ///   shapes, and runs an empty response as a model that outputs only its bias.
    /// - [`Error::WeightCountMismatch`] if the file does not hold `receptive_field`
    ///   weights, plus one for the bias. The count is checked before anything is
    ///   allocated, so a `receptive_field` far beyond the weights the file carries
    ///   costs nothing.
    /// - [`Error::ConfigTooLarge`] if that count overflows `usize`.
    pub fn new(model: &NamModel) -> Result<Self, Error> {
        let cfg = match &model.config {
            ModelConfig::Linear(cfg) => cfg,
            ModelConfig::WaveNet(_)
            | ModelConfig::Lstm(_)
            | ModelConfig::Slimmable(_)
            | ModelConfig::Sequential(_) => {
                return Err(Error::UnsupportedArchitecture(model.architecture.clone()))
            }
        };

        if cfg.in_channels != 1 || cfg.out_channels != 1 {
            return Err(Error::UnsupportedFeature(format!(
                "Linear with {} input and {} output channels (only 1 in, 1 out is supported)",
                cfg.in_channels, cfg.out_channels
            )));
        }

        // An empty response computes nothing: its output is the bias, or silence.
        // Refused like the other zero widths.
        if cfg.receptive_field == 0 {
            return Err(Error::UnsupportedFeature(
                "Linear receptive_field == 0".into(),
            ));
        }

        // Every tap is a weight in the file. Once the count matches, the response is
        // no longer than the file itself, and so is everything allocated below.
        let expected = expected_weight_count(cfg)?;
        if expected != model.weights.len() {
            return Err(Error::WeightCountMismatch {
                expected,
                found: model.weights.len(),
            });
        }

        let (response, rest) = model.weights.split_at(cfg.receptive_field);
        let hist_len = cfg.receptive_field - 1;
        // Room for a full block after the history, and for the history again, so
        // that moving it to the front copies no more than it frees.
        let len = hist_len
            .checked_add(hist_len.max(MAX_BLOCK))
            .ok_or(Error::ConfigTooLarge)?;

        Ok(Self {
            // Oldest first: the buffer runs forwards in time, the response backwards.
            taps: response.iter().rev().copied().collect(),
            bias: rest.first().copied().unwrap_or(0.0),
            buf: vec![0.0; len],
            hist_len,
            w: hist_len,
            settled: Vec::new(),
            expected_sample_rate: model.expected_sample_rate(),
            loudness: model.loudness(),
            input_level_dbu: model.input_level_dbu(),
            output_level_dbu: model.output_level_dbu(),
        })
    }

    /// Process a buffer of mono samples in place. Allocation-free.
    ///
    /// A buffer of any length is accepted; it is convolved in blocks of at most
    /// 1024 samples. The result is bit for bit that of calling
    /// [`Linear::process_sample`] on each sample, and the two share one history, so
    /// they can be mixed freely.
    ///
    /// The cost is one multiply and one add per tap for every sample, so it grows
    /// with the length of the response.
    pub fn process_buffer(&mut self, io: &mut [f32]) {
        for block in io.chunks_mut(MAX_BLOCK) {
            self.process_block(block);
        }
    }

    /// Process one mono sample. Allocation-free.
    ///
    /// The same computation as [`Linear::process_buffer`] on a block of one sample.
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let mut io = [x];
        self.process_block(&mut io);
        io[0]
    }

    /// Convolve one block of at most [`MAX_BLOCK`] samples in place.
    fn process_block(&mut self, io: &mut [f32]) {
        // Output `t` reads the `taps.len()` samples that end at input `t`.
        let first = self.append(io) - self.hist_len;
        let taps = self.taps.as_slice();
        for (t, y) in io.iter_mut().enumerate() {
            *y = self.bias + dot(taps, &self.buf[first + t..first + t + taps.len()]);
        }
    }

    /// Write one block of at most [`MAX_BLOCK`] samples after the history, and
    /// return where in [`Self::buf`] its first sample went.
    fn append(&mut self, block: &[f32]) -> usize {
        let n = block.len();
        debug_assert!(n <= MAX_BLOCK);
        // Out of room: move the newest `hist_len` samples back to the front. The
        // buffer has at least `hist_len` spare past them, so this happens at most
        // once per `hist_len.max(MAX_BLOCK)` samples.
        if self.w + n > self.buf.len() {
            self.buf.copy_within(self.w - self.hist_len..self.w, 0);
            self.w = self.hist_len;
        }
        let at = self.w;
        self.buf[at..at + n].copy_from_slice(block);
        self.w += n;
        at
    }

    /// Take `input` into the history and compute no output. Allocation-free.
    ///
    /// It leaves the model exactly where [`Linear::process_buffer`] on the same
    /// samples would, at the cost of a copy. For the prewarm of a
    /// [`Sequential`](crate::Sequential) that ends in a Linear: the chain's output
    /// is thrown away there, and convolving a long response over the whole of the
    /// chain's settling time to produce it would be most of the cost of loading.
    pub(crate) fn absorb(&mut self, input: &[f32]) {
        for block in input.chunks(MAX_BLOCK) {
            self.append(block);
        }
    }

    /// Clear the input history, returning the model to the state [`Linear::new`]
    /// built it in. Allocation-free.
    ///
    /// For a Linear on its own that state is also the settled one, so this is what
    /// [`Model::reset`](crate::Model::reset) does too. (Not for one that runs behind
    /// another model in a [`Sequential`](crate::Sequential): there the settled
    /// history holds that model's resting output, and `Model::reset` on the chain
    /// puts it back.)
    pub fn reset(&mut self) {
        // Only the newest `hist_len` samples are ever read again; anything after
        // them is overwritten by the next block before it is read.
        self.buf[..self.hist_len].fill(0.0);
        self.w = self.hist_len;
    }

    /// Remember the current history as the settled state
    /// [`Linear::restore_settled`] returns to. Allocates when that history is not
    /// silence; called once by [`crate::Model`] at construction.
    pub(crate) fn capture_settled(&mut self) {
        let history = &self.buf[self.w - self.hist_len..self.w];
        // Silence is what `reset` restores, so there is nothing to keep: a Linear
        // that is not behind another model costs no second buffer.
        self.settled = if history.iter().all(|sample| sample.to_bits() == 0) {
            Vec::new()
        } else {
            history.to_vec()
        };
    }

    /// Return to the history [`Linear::capture_settled`] saw: a copy, with no
    /// allocation. The same as [`Linear::reset`] when that history was silence, or
    /// when nothing was ever captured.
    pub(crate) fn restore_settled(&mut self) {
        if self.settled.is_empty() {
            self.reset();
            return;
        }
        // A captured history is `hist_len` samples long: nothing but `new` sets
        // either.
        self.buf[..self.hist_len].copy_from_slice(&self.settled);
        self.w = self.hist_len;
    }

    /// Length of the impulse response in taps: how many input samples, the current
    /// one included, each output sample depends on. The file's `receptive_field`.
    pub fn receptive_field(&self) -> usize {
        self.taps.len()
    }

    /// How many samples of silence it takes to settle the model: always `0`, as in
    /// NAM Core. A Linear's zero-filled history is already its settled state, so
    /// there is no `prewarm` to call.
    pub fn prewarm_samples(&self) -> usize {
        0
    }
}

/// Number of `f32`s the Linear `config` implies in the flat weight blob: the taps,
/// then the bias if there is one. [`Error::ConfigTooLarge`] if that overflows.
fn expected_weight_count(cfg: &LinearConfig) -> Result<usize, Error> {
    cfg.receptive_field
        .checked_add(usize::from(cfg.bias))
        .ok_or(Error::ConfigTooLarge)
}

/// Dot product of two slices of the same length.
///
/// The products go into [`LANES`] running sums side by side, which the compiler
/// turns into SIMD; one running sum it would have to add up in order. The order of
/// the additions is fixed here and does not depend on the instruction set, so every
/// build gives the same bits.
#[inline]
fn dot(taps: &[f32], signal: &[f32]) -> f32 {
    debug_assert_eq!(taps.len(), signal.len());
    let mut sums = [0.0_f32; LANES];
    let mut taps = taps.chunks_exact(LANES);
    let mut signal = signal.chunks_exact(LANES);
    for (a, b) in (&mut taps).zip(&mut signal) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    // Add up the running sums, then what did not fill a lane.
    let mut sum = 0.0;
    for lane in sums {
        sum += lane;
    }
    for (a, b) in taps.remainder().iter().zip(signal.remainder()) {
        sum += a * b;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_file(receptive_field: usize, bias: bool, weights: &[f32]) -> NamModel {
        NamModel {
            version: "0.5.4".into(),
            architecture: "Linear".into(),
            config: ModelConfig::Linear(LinearConfig {
                receptive_field,
                bias,
                in_channels: 1,
                out_channels: 1,
            }),
            weights: weights.to_vec(),
            sample_rate: None,
            metadata: None,
        }
    }

    fn linear(weights: &[f32]) -> Linear {
        Linear::new(&linear_file(weights.len(), false, weights)).expect("build")
    }

    fn run(model: &mut Linear, input: &[f32]) -> Vec<f32> {
        let mut io = input.to_vec();
        model.process_buffer(&mut io);
        io
    }

    /// A deterministic signal with no pattern a wrong tap could hide behind.
    fn signal(len: usize) -> Vec<f32> {
        let mut state = 0x2545_f491_u32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// The convolution written out directly from its definition, in `f64`:
    /// `y[t] = bias + sum_k weights[k] * x[t - k]`, with silence before the start.
    fn convolve(weights: &[f32], bias: f32, x: &[f32]) -> Vec<f64> {
        (0..x.len())
            .map(|t| {
                let sum: f64 = weights
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k <= t)
                    .map(|(k, &w)| f64::from(w) * f64::from(x[t - k]))
                    .sum();
                f64::from(bias) + sum
            })
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f64], tolerance: f64) {
        assert_eq!(got.len(), want.len());
        for (t, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (f64::from(g) - w).abs() <= tolerance,
                "sample {t}: got {g}, want {w}"
            );
        }
    }

    #[test]
    fn dot_sums_the_products() {
        // Lengths either side of a multiple of LANES, so both the side-by-side
        // sums and the tail are used. Small integers: every sum is exact.
        for len in [0, 1, 5, LANES - 1, LANES, LANES + 1, 3 * LANES + 7] {
            let a: Vec<f32> = (0..len).map(|i| (i % 7) as f32 - 3.0).collect();
            let b: Vec<f32> = (0..len).map(|i| (i % 5) as f32 + 1.0).collect();
            let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert_eq!(dot(&a, &b), want, "len {len}");
        }
    }

    #[test]
    fn an_identity_response_passes_the_input_through() {
        let x = signal(40);
        assert_eq!(run(&mut linear(&[1.0]), &x), x);
    }

    #[test]
    fn a_single_late_tap_is_a_pure_delay() {
        // The only non-zero weight is at index 3: the output is the input, three
        // samples late, after three samples of the silence that came before it.
        let x = signal(40);
        let got = run(&mut linear(&[0.0, 0.0, 0.0, 1.0]), &x);
        assert_eq!(&got[..3], &[0.0; 3]);
        assert_eq!(&got[3..], &x[..37]);
    }

    #[test]
    fn a_unit_impulse_returns_the_weights_in_file_order() {
        // `weights[0]` is the tap on the current sample: the response is causal.
        let weights = [1.0, 2.0, 3.0, 4.0];
        let got = run(&mut linear(&weights), &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(got, [1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
    }

    #[test]
    fn the_bias_is_the_last_weight_and_is_added_to_every_sample() {
        let file = linear_file(4, true, &[1.0, 2.0, 3.0, 4.0, 0.5]);
        let mut model = Linear::new(&file).expect("build");
        let got = run(&mut model, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(got, [1.5, 2.5, 3.5, 4.5, 0.5, 0.5]);
    }

    #[test]
    fn silence_leaves_a_model_with_a_bias_where_it_started() {
        // Why there is nothing to prewarm: silence in, the bias out, from the first
        // sample, and the samples after it are those of a fresh model.
        let file = linear_file(4, true, &[1.0, 2.0, 3.0, 4.0, 0.5]);
        let mut model = Linear::new(&file).expect("build");
        assert_eq!(model.prewarm_samples(), 0);
        assert_eq!(run(&mut model, &[0.0; 9]), [0.5; 9]);

        let x = signal(20);
        let after_silence = run(&mut model, &x);
        let fresh = run(&mut Linear::new(&file).expect("build"), &x);
        assert_eq!(after_silence, fresh);
    }

    #[test]
    fn matches_the_convolution_written_out() {
        // Responses shorter than, equal to and longer than a block, across more than
        // one move of the history back to the front of its buffer.
        for taps in [1, 2, 17, 64, MAX_BLOCK, MAX_BLOCK + 1, 2500] {
            let weights: Vec<f32> = signal(taps).iter().map(|w| w / taps as f32).collect();
            let x = signal(3 * MAX_BLOCK + 2 * taps + 11);
            let file = linear_file(taps, true, &[&weights[..], &[0.25]].concat());
            let got = run(&mut Linear::new(&file).expect("build"), &x);
            assert_close(&got, &convolve(&weights, 0.25, &x), 1e-5);
        }
    }

    #[test]
    fn blocks_of_any_size_equal_the_per_sample_path_bit_for_bit() {
        for taps in [1, 5, 300, MAX_BLOCK + 300] {
            let weights: Vec<f32> = signal(taps).iter().map(|w| w / taps as f32).collect();
            let file = linear_file(taps, true, &[&weights[..], &[-0.125]].concat());
            let x = signal(6 * MAX_BLOCK + 77);

            let mut per_sample = Linear::new(&file).expect("build");
            let want: Vec<f32> = x.iter().map(|&s| per_sample.process_sample(s)).collect();

            // One call, longer than a block.
            let whole = run(&mut Linear::new(&file).expect("build"), &x);
            assert_eq!(whole, want, "{taps} taps, one call");

            // The two entry points interleaved mid-stream, in uneven blocks.
            let mut mixed = Linear::new(&file).expect("build");
            let mut got = Vec::with_capacity(x.len());
            let sizes = [MAX_BLOCK, 1, 700, 2 * MAX_BLOCK + 5, 3, 64, 0, 511];
            let mut rest = &x[..];
            for (i, &size) in sizes.iter().cycle().enumerate() {
                if rest.is_empty() {
                    break;
                }
                let (now, later) = rest.split_at(size.min(rest.len()));
                if i % 3 == 2 {
                    got.extend(now.iter().map(|&s| mixed.process_sample(s)));
                } else {
                    got.extend(run(&mut mixed, now));
                }
                rest = later;
            }
            assert_eq!(got, want, "{taps} taps, mixed");
        }
    }

    #[test]
    fn reset_returns_to_the_fresh_state() {
        for taps in [1, 4, MAX_BLOCK + 9] {
            let weights: Vec<f32> = signal(taps).iter().map(|w| w / taps as f32).collect();
            let file = linear_file(taps, false, &weights);
            let x = signal(2 * MAX_BLOCK + 50);
            let mut model = Linear::new(&file).expect("build");
            let fresh = run(&mut model, &x);
            // Stop mid-buffer, so the reset has stale samples on both sides of it.
            run(&mut model, &x[..333]);
            model.reset();
            assert_eq!(run(&mut model, &x), fresh, "{taps} taps");
        }
    }

    #[test]
    fn restore_settled_returns_to_the_history_capture_settled_saw() {
        // Behind another model in a Sequential the input a Linear settles against
        // is that model's resting output, not silence, so its settled history is
        // not zeros. Across the lengths where the history sits before, at and past
        // the end of a block, and with none at all (one tap).
        for taps in [1, 2, 4, MAX_BLOCK, MAX_BLOCK + 9] {
            let weights: Vec<f32> = signal(taps).iter().map(|w| w / taps as f32).collect();
            let file = linear_file(taps, true, &[&weights[..], &[0.25]].concat());
            let x = signal(2 * MAX_BLOCK + 50);

            // The state to come back to: a steady 0.3 for longer than the response.
            let mut model = Linear::new(&file).expect("build");
            run(&mut model, &vec![0.3; 2 * taps + 7]);
            model.capture_settled();
            let want = run(&mut model, &x);

            // Stop mid-buffer, so the restore has stale samples on both sides of it.
            run(&mut model, &x[..333]);
            model.restore_settled();
            assert_eq!(run(&mut model, &x), want, "{taps} taps");
            model.restore_settled();
            assert_eq!(run(&mut model, &x), want, "{taps} taps, second restore");

            // `reset` is still the zero-filled state, whatever was captured.
            model.reset();
            let fresh = run(&mut Linear::new(&file).expect("build"), &x);
            assert_eq!(run(&mut model, &x), fresh, "{taps} taps, reset");
        }
    }

    #[test]
    fn absorb_leaves_the_model_where_processing_would() {
        for taps in [1, 5, 300, MAX_BLOCK + 300] {
            let weights: Vec<f32> = signal(taps).iter().map(|w| w / taps as f32).collect();
            let file = linear_file(taps, true, &[&weights[..], &[-0.125]].concat());
            let x = signal(3 * MAX_BLOCK + 77);
            let probe = signal(2 * MAX_BLOCK + 9);

            let mut processed = Linear::new(&file).expect("build");
            run(&mut processed, &x);
            let want = run(&mut processed, &probe);

            // In one go, and in uneven pieces that straddle a block.
            let mut absorbed = Linear::new(&file).expect("build");
            absorbed.absorb(&x);
            assert_eq!(run(&mut absorbed, &probe), want, "{taps} taps, one call");

            let mut pieces = Linear::new(&file).expect("build");
            for piece in x.chunks(700) {
                pieces.absorb(piece);
            }
            assert_eq!(run(&mut pieces, &probe), want, "{taps} taps, in pieces");
        }
    }

    #[test]
    fn restore_settled_is_reset_when_the_model_settled_on_silence() {
        // On its own a Linear settles with silence in its history, captured or not.
        let weights = [1.0, 2.0, 3.0, 4.0, 0.5];
        let file = linear_file(4, true, &weights);
        let x = signal(64);
        let fresh = run(&mut Linear::new(&file).expect("build"), &x);

        let mut never_captured = Linear::new(&file).expect("build");
        run(&mut never_captured, &x);
        never_captured.restore_settled();
        assert_eq!(run(&mut never_captured, &x), fresh);

        let mut captured = Linear::new(&file).expect("build");
        run(&mut captured, &[0.0; 9]);
        captured.capture_settled();
        assert!(captured.settled.is_empty(), "silence needs no copy");
        run(&mut captured, &x);
        captured.restore_settled();
        assert_eq!(run(&mut captured, &x), fresh);
    }

    #[test]
    fn receptive_field_is_the_number_of_taps() {
        assert_eq!(linear(&[1.0]).receptive_field(), 1);
        assert_eq!(linear(&[0.5; 37]).receptive_field(), 37);
    }

    #[test]
    fn a_wrong_weight_count_is_rejected() {
        for (receptive_field, bias, count) in [
            (4, false, 3),
            (4, false, 5),
            (4, true, 4),
            (4, true, 6),
            // A response far longer than the file: refused on the count alone.
            (usize::MAX / 2, false, 4),
        ] {
            let file = linear_file(receptive_field, bias, &vec![0.0; count]);
            match Linear::new(&file) {
                Err(Error::WeightCountMismatch { expected, found }) => {
                    assert_eq!(expected, receptive_field + usize::from(bias));
                    assert_eq!(found, count);
                }
                other => panic!("({receptive_field}, {bias}, {count}): got {other:?}"),
            }
        }
    }

    #[test]
    fn a_weight_count_that_overflows_is_config_too_large() {
        let file = linear_file(usize::MAX, true, &[0.0; 4]);
        assert!(matches!(Linear::new(&file), Err(Error::ConfigTooLarge)));
    }

    #[test]
    fn an_empty_response_is_unsupported() {
        for (bias, weights) in [(false, &[][..]), (true, &[0.5][..])] {
            match Linear::new(&linear_file(0, bias, weights)) {
                Err(Error::UnsupportedFeature(msg)) => {
                    assert!(msg.contains("receptive_field"), "msg={msg}");
                }
                other => panic!("bias {bias}: got {other:?}"),
            }
        }
    }

    #[test]
    fn other_channel_shapes_are_unsupported_and_named() {
        // (in, out, weights NAM Core expects for a 2-tap response of that shape)
        for (in_channels, out_channels, count) in [(2, 2, 2), (1, 2, 4), (2, 1, 4), (0, 1, 2)] {
            let mut file = linear_file(2, false, &vec![0.0; count]);
            if let ModelConfig::Linear(cfg) = &mut file.config {
                cfg.in_channels = in_channels;
                cfg.out_channels = out_channels;
            }
            match Linear::new(&file) {
                Err(Error::UnsupportedFeature(msg)) => {
                    let shape = format!("{in_channels} input and {out_channels} output");
                    assert!(msg.contains(&shape), "msg={msg}");
                }
                other => panic!("{in_channels} -> {out_channels}: got {other:?}"),
            }
        }
    }

    #[test]
    fn linear_new_rejects_other_architectures() {
        let lstm = r#"{
            "version": "0.5.4", "architecture": "LSTM",
            "config": { "input_size": 1, "hidden_size": 1, "num_layers": 1 },
            "weights": [1.0,0.0, 0.0,0.0, 2.0,0.0, 0.0,0.0, 0.0,0.0,0.0,0.0, 0.0, 0.0, 3.0, 0.5]
        }"#;
        let file = NamModel::from_json_str(lstm).unwrap();
        assert!(matches!(
            Linear::new(&file),
            Err(Error::UnsupportedArchitecture(a)) if a == "LSTM"
        ));
    }
}
