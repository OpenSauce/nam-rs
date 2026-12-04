//! Real-time WaveNet inference.
//!
//! [`WaveNet`] is built once from a parsed [`NamModel`] (which may allocate), then
//! run on the audio thread via [`WaveNet::process_buffer`], which never allocates.
//! All scratch buffers are pre-allocated in [`WaveNet::new`].
//!
//! The forward pass is a port of NAM's WaveNet, built bottom-up from the `conv`,
//! `layer`, `array`, and `head` submodules (each unit-tested) and validated end-to-end
//! against the reference in `tests/parity.rs`.
//!
//! Two top-level features are supported beyond the layer-array stack: an optional
//! **post-stack head** (an `activation → Conv1d` chain run after the arrays, with
//! `head_scale` scaling its input; its output is the model output) and an optional
//! **`condition_dsp`** (a nested standalone [`crate::Model`] whose output replaces the
//! raw mono input as the conditioning fed to every array — the raw input still drives
//! the first array's layer input, matching NAM Core). The `condition_dsp` may emit
//! several output channels, producing an N-wide planar conditioning fed to every array
//! (`condition_size` must equal that channel count); the outer WaveNet stays
//! mono-output.

use crate::error::Error;
use crate::model::{
    ActivationSpec, GatingMode, LayerArrayConfig, ModelConfig, NamModel, WaveNetConfig,
};
use crate::reader::Reader;

mod activation;
pub(crate) use activation::{sigmoid, tanh};
#[cfg(all(target_arch = "x86_64", feature = "x86-fma"))]
pub(crate) use conv::fused_available;
#[cfg(target_arch = "x86_64")]
pub(crate) use conv::{avx2_available, Build};
mod array;
mod conv;
mod film;
mod gating;
mod head;
mod layer;

use activation::Activation;
use array::LayerArray;
use conv::{history_geometry, Conv1d, MAX_BLOCK};
use gating::Gating;
use head::PostStackHead;
use layer::{Layer, LayerDims, LayerWeights};

/// Silence is pushed through [`WaveNet::prewarm`] in chunks of this many samples, from
/// a buffer on the stack, so prewarming allocates nothing.
const PREWARM_CHUNK: usize = 512;

/// The longest receptive field a WaveNet may have, in samples. A config that adds up
/// to more is refused with [`Error::ConfigTooLarge`] before the model allocates
/// anything. (A model that is only too long together with its nested
/// `condition_dsp` is found out once that nested model, which passed this check
/// itself, has been built.)
///
/// The receptive field is the one size in a WaveNet config that the weight count says
/// nothing about, because a dilation costs no weights. Two costs at load follow from
/// it all the same. Every sample of it is a column of convolution history to
/// allocate, and [`Model::from_nam`](crate::Model::from_nam) prewarms the model by
/// running it over that many samples. With no ceiling, one absurd dilation in a file
/// aborts the process on a failed allocation, or keeps the loader busy for as long as
/// the file's author likes.
///
/// `2^20` samples is about 22 seconds at 48 kHz. No real model is near it: NAM's
/// standard WaveNet has a receptive field of 4093 samples and the longest in use run
/// to the low tens of thousands, which leaves a wide margin even for a model trained
/// at a high sample rate. At the ceiling a channel of history is about 8 MiB, and
/// the prewarm of a network the size of the standard one takes about half a second
/// on a desktop CPU.
///
/// Strictly, it is the prewarm length that is held to this: the same sum, started
/// from the nested `condition_dsp`'s prewarm length where the receptive field starts
/// from its receptive field. So the ceiling holds for the whole chain, not for each
/// model in it. The two lengths differ only when an LSTM is nested: it has no
/// receptive field but prewarms for half a second, so a WaveNet over an LSTM is
/// refused at a receptive field that much below `2^20`. (Or when a Linear is: its
/// taps count toward the receptive field and it prewarms for nothing. The receptive
/// field is held to the ceiling too, so that is the length that decides there.)
const MAX_RECEPTIVE_FIELD: usize = 1 << 20;

/// The most convolution history one load may allocate, in `f32`s, counted over every
/// WaveNet in the file: nested `condition_dsp`s and all the submodels of a container
/// included. A file that needs more is refused with [`Error::ConfigTooLarge`] before
/// anything is allocated.
///
/// [`MAX_RECEPTIVE_FIELD`] bounds the history of one channel of one model. The
/// allocation is that times the channel count, and again times the number of
/// submodels, and a file can make either large for a few bytes each. So the total is
/// bounded too, and as one budget for the whole file, not one per model.
///
/// `2^26` values is 256 MiB. (The settled state kept for
/// [`Model::reset`](crate::Model::reset) is a copy of the live part of each history,
/// at most half as much again.) NAM's standard WaveNet keeps about 0.3 million
/// values, a little over 1 MiB, so the budget is more than two hundred times what a
/// real model uses. A 32-channel model at the receptive-field ceiling about fills it.
const MAX_HISTORY_FLOATS: usize = 1 << 26;

/// A ready-to-run WaveNet, with all scratch buffers pre-allocated.
#[derive(Debug)]
pub struct WaveNet {
    arrays: Vec<LayerArray>,
    /// Optional post-stack head: an `activation → Conv1d` chain run after the arrays.
    /// When present, `head_scale` scales the head's *input* and the chain's output is
    /// the model output; when absent, output = `head_scale · final_head_output`.
    post_stack_head: Option<Box<PostStackHead>>,
    /// Pre-allocated `[head_in_channels][MAX_BLOCK]` scratch holding the
    /// `head_scale`-scaled final head output fed into `post_stack_head`. Keeps the
    /// hot path allocation-free.
    head_scale_scratch: Vec<f32>,
    /// Optional nested `condition_dsp` model. When present, its output replaces the
    /// raw mono input as the conditioning fed to every array; the raw input still
    /// drives the first array's layer input (NAMCore semantics). Boxed to break the
    /// `Model → WaveNet → Model` type cycle. It is mono-in but may emit several output
    /// channels (`cond_out_ch`), which become the N-wide conditioning fed to the arrays.
    condition_dsp: Option<Box<crate::Model>>,
    /// Conditioning width fed to every array: `condition_dsp.num_output_channels()`
    /// when a `condition_dsp` is present, else `1` (the raw mono input). Every array's
    /// `condition_size` must equal this (validated in [`WaveNet::new`], mirroring
    /// NAMCore's assert).
    cond_out_ch: usize,
    /// Pre-allocated `cond_out_ch × MAX_BLOCK` planar `[ch][t]` scratch holding the
    /// conditioning (`condition_dsp(input)`, or a mirror of the raw input when there's
    /// no `condition_dsp`); reused each chunk so the hot path allocates nothing.
    cond_dsp_out: Vec<f32>,
    head_scale: f32,
    /// Samples of input history the deepest dilated tap reaches back over; equals
    /// the model's warmup length / processing latency in samples.
    receptive_field: usize,
    /// Samples of silence [`WaveNet::prewarm`] pushes. Equal to `receptive_field`
    /// unless a nested `condition_dsp` needs longer than its receptive field.
    prewarm_samples: usize,
    /// Whether [`WaveNet::capture_settled`] has run, i.e. whether there is a settled
    /// state for [`WaveNet::restore_settled`] to copy back.
    settled_captured: bool,
    /// Head-accumulator width of the first array (its incoming head is silence this
    /// wide).
    head_in0: usize,
    /// Head signal carried between arrays (two buffers, ping-ponged).
    head_a: Vec<f32>,
    head_b: Vec<f32>,
    /// Layer signal carried between arrays (two buffers, ping-ponged).
    sig_a: Vec<f32>,
    sig_b: Vec<f32>,
    /// Planar `[width][MAX_BLOCK]` block-path twins of the carry buffers, plus a
    /// scratch copy of the conditioning chunk. Used by [`WaveNet::process_buffer`].
    head_a_blk: Vec<f32>,
    head_b_blk: Vec<f32>,
    sig_a_blk: Vec<f32>,
    sig_b_blk: Vec<f32>,
    cond_blk: Vec<f32>,
    /// The loudness of the model
    pub(crate) loudness: Option<f32>,
    /// The input level of the model in dBu
    pub(crate) input_level_dbu: Option<f32>,
    /// The output level of the model in dBu
    pub(crate) output_level_dbu: Option<f32>,
    /// The expected sample rate
    pub(crate) expected_sample_rate: f64,
}

impl WaveNet {
    /// Build a runnable model from a parsed `.nam` file.
    ///
    /// All allocation happens here. Fails if the architecture is unsupported, an
    /// activation is unknown, the layer-arrays do not fit together, a `condition_dsp`
    /// is at another sample rate than the WaveNet (see "Sample rate" in the
    /// crate-level docs), or the flat weight blob does not match the config. Fails
    /// with [`Error::ConfigTooLarge`], without building the model, if the prewarm
    /// length or the convolution history the config asks for is implausibly large;
    /// that error lists the ceilings.
    ///
    /// This is the raw constructor: the model starts from zero-filled history and is
    /// **not** prewarmed, so its first [`receptive_field`](Self::receptive_field)
    /// samples are a startup transient. [`Model::from_nam`](crate::Model::from_nam)
    /// is the one that returns a settled model, as NAM Core's factory does and its
    /// constructors do not. Call [`WaveNet::prewarm`] to settle a model built here.
    ///
    /// A top-level model is mono-output: this rejects a config whose forward pass
    /// would emit more than one channel (a last-array `head_size > 1` with no
    /// post-stack head), which the mono [`process_buffer`](Self::process_buffer) would
    /// otherwise silently truncate to row 0. (A *multi-channel* WaveNet is only valid
    /// nested as a `condition_dsp`; that path is built via the internal
    /// `new_conditioning`.)
    pub fn new(model: &NamModel) -> Result<Self, Error> {
        Self::build(model, false)
    }

    /// Build a WaveNet for use as a nested `condition_dsp`, where a multi-channel
    /// output is expected (its N rows become the parent arrays' conditioning). Unlike
    /// [`Self::new`], this does not require mono output.
    pub(crate) fn new_conditioning(model: &NamModel) -> Result<Self, Error> {
        Self::build(model, true)
    }

    fn build(model: &NamModel, allow_multi_output: bool) -> Result<Self, Error> {
        let cfg = match &model.config {
            crate::model::ModelConfig::WaveNet(cfg) => cfg,
            crate::model::ModelConfig::Lstm(_)
            | crate::model::ModelConfig::Linear(_)
            | crate::model::ModelConfig::Slimmable(_)
            | crate::model::ModelConfig::Sequential(_) => {
                return Err(Error::UnsupportedArchitecture(model.architecture.clone()))
            }
        };

        check_unsupported_features(cfg)?;
        check_wiring(cfg)?;
        check_condition_dsp_sample_rate(model, cfg)?;

        // Bound the sizes the weight count cannot, before this model allocates
        // anything: a dilation costs no weights, so `expected_weight_count` lets any
        // through. First the history this model and everything nested in it would
        // allocate, then this model's own receptive field. (The receptive field is
        // checked again below, once the nested `condition_dsp` is built and its
        // length is known.)
        check_history_budget(model)?;
        receptive_field(cfg, 1)?;

        // A top-level model is mono-output. With no post-stack head, a last-array
        // `head_size > 1` would have the mono `process_buffer` silently emit only row 0;
        // reject it up front. (`new_conditioning` sets `allow_multi_output` for the
        // nested condition_dsp path, where the N rows legitimately become the parent's
        // conditioning.) When a post-stack head IS present its builder enforces
        // `out_channels == 1`, which covers the head's output width for every path.
        if !allow_multi_output && cfg.post_stack_head.is_none() {
            let out_ch = cfg.layers.last().map_or(1, |la| la.head_size);
            if out_ch != 1 {
                return Err(Error::UnsupportedFeature(format!(
                    "top-level WaveNet must be mono-output, but produces {out_ch} channels \
                     (a multi-channel WaveNet is only valid as a nested condition_dsp)"
                )));
            }
        }

        // Build the nested condition_dsp eagerly (off the audio thread). It carries
        // its own weights in its nested `.nam` and consumes nothing from the parent
        // blob, so `expected_weight_count` / the `r.remaining() == 0` assert are
        // unaffected. A failing nested build fails fast here.
        let condition_dsp = match &cfg.condition_dsp {
            Some(nested) => Some(Box::new(crate::Model::from_nam_conditioning(nested)?)),
            None => None,
        };

        // Conditioning width: the condition_dsp's output-channel count, else the
        // model's own input, which is mono. Every array's `condition_size` must match
        // it, or the mixin conv (and any FiLM) would read the wrong number of
        // conditioning rows. With a condition_dsp this mirrors NAMCore's check
        // (model.cpp, the `WaveNet` constructor). Without one NAMCore checks nothing:
        // its conditioning is then `in_channels` rows wide (`_get_condition_dim`) and
        // a mismatch goes to Eigen unchecked, so there is no shape to stay compatible
        // with. A build-time check, off the audio thread.
        let cond_out_ch = condition_dsp
            .as_ref()
            .map_or(1, |m| m.num_output_channels());
        for (i, la) in cfg.layers.iter().enumerate() {
            if la.condition_size != cond_out_ch {
                let conditioning = match &condition_dsp {
                    Some(_) => "condition_dsp output channels",
                    None => "the mono input that is the conditioning without a condition_dsp",
                };
                return Err(Error::UnsupportedFeature(format!(
                    "condition_size of layer-array {i} ({}) != {conditioning} ({cond_out_ch})",
                    la.condition_size
                )));
            }
        }

        // The receptive field starts from the condition_dsp's (else 1), as NAMCore's
        // prewarm does. The prewarm length is the same sum started from the
        // condition_dsp's PREWARM length, which is longer than its receptive field
        // when it is recurrent. Both are held to `MAX_RECEPTIVE_FIELD` here, before
        // this model allocates anything of its own.
        let rf_base = condition_dsp.as_ref().map_or(1, |m| m.receptive_field());
        let prewarm_base = condition_dsp.as_ref().map_or(1, |m| m.prewarm_samples());
        let rf = receptive_field(cfg, rf_base)?;
        let prewarm_samples = receptive_field(cfg, prewarm_base)?;

        let expected = expected_weight_count(cfg)?;
        if expected != model.weights.len() {
            return Err(Error::WeightCountMismatch {
                expected,
                found: model.weights.len(),
            });
        }

        let mut r = Reader::new(&model.weights);
        let mut arrays = Vec::with_capacity(cfg.layers.len());
        for la in &cfg.layers {
            arrays.push(build_array(&mut r, la)?);
        }
        // Head-carry invariant: each array's head *output* (its `head_size`-wide head
        // rechannel result) is seeded into the next array's head *accumulator*, whose
        // width is that array's `head_in` (`head1x1.active ? head1x1_out : bottleneck`).
        // So the producer's head width must match the consumer's accumulator width:
        // `arrays[i-1].head_size() == arrays[i].head_in()`. (For A1, head_in == channels
        // == head_size, so this reduces to the old `head_size == channels` chain.) Guard
        // it explicitly so a multi-array model chaining mismatched widths fails loudly
        // here instead of silently reading stale/garbage head rows.
        for i in 1..arrays.len() {
            let produced = arrays[i - 1].head_size();
            let consumed = arrays[i].head_in();
            if produced != consumed {
                return Err(Error::UnsupportedFeature(format!(
                    "layer-array head-carry width mismatch: array {} head_size {produced} \
                     != array {i} head_in {consumed}",
                    i - 1
                )));
            }
        }

        let post_stack_head = match &cfg.post_stack_head {
            Some(hc) => {
                let in_channels = arrays.last().map_or(0, LayerArray::head_size);
                Some(Box::new(build_post_stack_head(&mut r, hc, in_channels)?))
            }
            None => None,
        };

        let head_scale = r.take(1)[0];
        // The up-front check guarantees `expected == weights.len()`; this asserts the
        // other half of the invariant — that building consumed exactly `expected`, so
        // `expected_weight_count` and the `build_array` consumption order agree.
        // A hard assert (not `debug_assert`): if the count formula and the consumption
        // order ever drift, under-consumption would otherwise leave the model silently
        // mis-built in release. (Over-consumption already panics in `Reader::take`.)
        assert_eq!(
            r.remaining(),
            0,
            "build_array consumed fewer weights than expected_weight_count claimed"
        );

        let max_ch = arrays.iter().map(LayerArray::channels).max().unwrap_or(1);
        let max_head = arrays.iter().map(LayerArray::head_size).max().unwrap_or(1);
        let max_head_in = arrays.iter().map(LayerArray::head_in).max().unwrap_or(1);
        // The head carry buffer holds either a producer's `head_size`-wide output or a
        // consumer's `head_in`-wide accumulator seed, so size it to the max of both.
        let head_w = max_ch.max(max_head).max(max_head_in).max(1);
        let sig_w = max_ch.max(1);
        // First array's incoming head is silence of its accumulator width (`head_in`).
        let head_in0 = arrays.first().map_or(0, LayerArray::head_in);

        let head_in_channels = post_stack_head
            .as_ref()
            .map_or(0, |h| h.in_channels())
            .max(1);

        Ok(Self {
            arrays,
            post_stack_head,
            head_scale_scratch: vec![0.0; head_in_channels * MAX_BLOCK],
            condition_dsp,
            cond_out_ch,
            cond_dsp_out: vec![0.0; cond_out_ch * MAX_BLOCK],
            head_scale,
            receptive_field: rf,
            prewarm_samples,
            settled_captured: false,
            head_in0,
            head_a: vec![0.0; head_w],
            head_b: vec![0.0; head_w],
            sig_a: vec![0.0; sig_w],
            sig_b: vec![0.0; sig_w],
            head_a_blk: vec![0.0; head_w * MAX_BLOCK],
            head_b_blk: vec![0.0; head_w * MAX_BLOCK],
            sig_a_blk: vec![0.0; sig_w * MAX_BLOCK],
            sig_b_blk: vec![0.0; sig_w * MAX_BLOCK],
            cond_blk: vec![0.0; MAX_BLOCK],
            expected_sample_rate: model.expected_sample_rate(),
            loudness: model.loudness(),
            input_level_dbu: model.input_level_dbu(),
            output_level_dbu: model.output_level_dbu(),
        })
    }

    /// Receptive field in samples: how far back the deepest dilated tap reaches.
    ///
    /// This is the model's warmup length and its processing latency. The first
    /// `receptive_field()` output samples of a model straight out of
    /// [`WaveNet::new`] or [`reset`](Self::reset) are a startup transient computed
    /// against zero-filled history. [`WaveNet::prewarm`] removes it, and
    /// [`Model::from_nam`](crate::Model::from_nam) does that for you.
    pub fn receptive_field(&self) -> usize {
        self.receptive_field
    }

    /// How many samples of silence [`WaveNet::prewarm`] pushes.
    ///
    /// This is NAM Core's prewarm length for a WaveNet: the sum of the layer-array
    /// and post-stack-head receptive fields, seeded with `1`, or with the nested
    /// `condition_dsp`'s own prewarm length when the model has one. It equals
    /// [`WaveNet::receptive_field`] unless a `condition_dsp` settles in more or fewer
    /// samples than its own receptive field: an LSTM needs longer, a Linear none.
    pub fn prewarm_samples(&self) -> usize {
        self.prewarm_samples
    }

    /// Settle the model against silence by pushing [`WaveNet::prewarm_samples`]
    /// zeros through it, the nested `condition_dsp` included. See
    /// [`Model::prewarm`](crate::Model::prewarm).
    pub fn prewarm(&mut self) {
        let mut silence = [0.0_f32; PREWARM_CHUNK];
        let mut left = self.prewarm_samples;
        while left > 0 {
            let n = left.min(PREWARM_CHUNK);
            // `process_buffer` runs in place, so the chunk has to be zeroed again.
            silence[..n].fill(0.0);
            self.process_buffer(&mut silence[..n]);
            left -= n;
        }
    }

    #[cfg(test)]
    pub(super) fn has_condition_dsp(&self) -> bool {
        self.condition_dsp.is_some()
    }

    /// Process a buffer of mono samples in place.
    ///
    /// Runs the block kernel: each `MAX_BLOCK`-sized chunk is pushed through one
    /// array (and one layer) at a time, keeping each weight matrix hot across the
    /// whole chunk. Bit-for-bit equivalent to looping [`Self::process_sample`], and
    /// it shares the same streaming history, so the two are interchangeable.
    ///
    /// **Real-time contract:** no heap allocation, locks, or syscalls. Enforced by
    /// `tests/rt_safety.rs`.
    pub fn process_buffer(&mut self, io: &mut [f32]) {
        if self.arrays.is_empty() {
            for s in io.iter_mut() {
                *s *= self.head_scale;
            }
            return;
        }
        let mut off = 0;
        while off < io.len() {
            let n = (io.len() - off).min(MAX_BLOCK);
            self.process_chunk(&mut io[off..off + n], n);
            off += n;
        }
    }

    /// Number of output channels this WaveNet emits, matching NAMCore
    /// (`WaveNet::NumOutputChannels`): the post-stack head's `out_channels` when a head
    /// is present, else the last layer-array's `head_size`. The outer model is mono
    /// (`1`); this is consulted when this WaveNet is a nested `condition_dsp` whose
    /// rows become the parent's N-wide conditioning.
    pub(crate) fn num_output_channels(&self) -> usize {
        match &self.post_stack_head {
            Some(h) => h.out_channels(),
            None => self.arrays.last().map_or(1, LayerArray::head_size),
        }
    }

    /// Run one `n <= MAX_BLOCK` chunk through every array via the planar block path,
    /// leaving the last array's head output in `head_a_blk` (`last_head_size × n`,
    /// planar). **Requires** `self.cond_blk[..n]` to already hold the mono layer input.
    /// Shared by the mono `process_chunk` and the multi-channel `process_block_multi`.
    fn run_arrays_block(&mut self, n: usize) {
        // The conditioning fed to every array is `condition_dsp(input)` when present,
        // else the raw input (NAMCore `_process_condition`). Fill it uniformly into
        // `cond_dsp_out` so the array loop always reads the same `cond_ch × n` planar
        // slice — the condition_dsp may emit several rows (`cond_ch`).
        let cond_ch = self.cond_out_ch;
        if let Some(cdsp) = &mut self.condition_dsp {
            cdsp.process_block_multi(
                &self.cond_blk[..n],
                &mut self.cond_dsp_out[..cond_ch * n],
                n,
            );
        } else {
            self.cond_dsp_out[..n].copy_from_slice(&self.cond_blk[..n]); // cond_ch == 1
        }

        // First array: layer input is the raw signal; condition is the `cond_ch × n`
        // conditioning; the incoming head is silence (`head_in`-wide).
        self.head_a_blk[..self.head_in0 * n].fill(0.0);
        {
            let hin = self.arrays[0].head_in();
            let ch = self.arrays[0].channels();
            let hs = self.arrays[0].head_size();
            self.arrays[0].process_block(
                &self.cond_blk[..n],
                &self.cond_dsp_out[..cond_ch * n],
                &self.head_a_blk[..hin * n],
                &mut self.head_b_blk[..hs * n],
                &mut self.sig_b_blk[..ch * n],
                n,
            );
        }
        std::mem::swap(&mut self.head_a_blk, &mut self.head_b_blk);
        std::mem::swap(&mut self.sig_a_blk, &mut self.sig_b_blk);

        for i in 1..self.arrays.len() {
            let in_w = self.arrays[i - 1].channels();
            let hin = self.arrays[i].head_in();
            let ch = self.arrays[i].channels();
            let hs = self.arrays[i].head_size();
            self.arrays[i].process_block(
                &self.sig_a_blk[..in_w * n],
                &self.cond_dsp_out[..cond_ch * n],
                &self.head_a_blk[..hin * n],
                &mut self.head_b_blk[..hs * n],
                &mut self.sig_b_blk[..ch * n],
                n,
            );
            std::mem::swap(&mut self.head_a_blk, &mut self.head_b_blk);
            std::mem::swap(&mut self.sig_a_blk, &mut self.sig_b_blk);
        }
    }

    /// Run one `n <= MAX_BLOCK` chunk through every array via the planar block path.
    /// `chunk` is the mono input and is overwritten with the (mono) output.
    ///
    /// This is the in-place, mono-output specialization of [`Self::process_block_multi`]
    /// (the outer model's final head is one channel); it shares the array stack via
    /// [`Self::run_arrays_block`] and only the final emit differs.
    fn process_chunk(&mut self, chunk: &mut [f32], n: usize) {
        // The raw mono input drives the first array's *layer input* and (when there's
        // no condition_dsp) the conditioning; copy it out before we overwrite `chunk`.
        self.cond_blk[..n].copy_from_slice(chunk);
        self.run_arrays_block(n);

        // After the final swap, head_a_blk holds the last array's head output.
        match &mut self.post_stack_head {
            None => {
                // No post-stack head: output = head_scale · final head (head_size 1,
                // so row 0 is the per-sample head signal).
                for (t, s) in chunk.iter_mut().enumerate() {
                    *s = self.head_scale * self.head_a_blk[t];
                }
            }
            Some(head) => {
                // head_scale scales the head's INPUT, then the chain runs and its
                // output is the model output. The final head output is `in_ch × n`,
                // planar; scale it into pre-allocated scratch, then run the head.
                let in_ch = head.in_channels();
                let scaled = &mut self.head_scale_scratch[..in_ch * n];
                for (s, &h) in scaled.iter_mut().zip(&self.head_a_blk[..in_ch * n]) {
                    *s = self.head_scale * h;
                }
                let out = head.process_block(scaled, n); // [out_channels=1][n]
                chunk.copy_from_slice(&out[..n]);
            }
        }
    }

    /// Run one `n <= MAX_BLOCK` chunk through every array, emitting
    /// `num_output_channels() × n` planar `[ch][t]` into `out` from mono `input[..n]`.
    ///
    /// This is the multi-channel-output twin of [`Self::process_chunk`]: used when this
    /// WaveNet is a nested `condition_dsp` whose rows become the parent's conditioning
    /// (the outer model emits one channel and uses the mono path). Allocation-free.
    pub(crate) fn process_block_multi(&mut self, input: &[f32], out: &mut [f32], n: usize) {
        if self.arrays.is_empty() {
            // No arrays: output = head_scale · input, mono (n_out == 1).
            for (o, &x) in out[..n].iter_mut().zip(&input[..n]) {
                *o = self.head_scale * x;
            }
            return;
        }
        self.cond_blk[..n].copy_from_slice(&input[..n]);
        self.run_arrays_block(n);

        // After the final swap, head_a_blk holds the last array's head output.
        match &mut self.post_stack_head {
            None => {
                // No post-stack head: output = head_scale · final head, all `oc` rows.
                let oc = self.arrays.last().map_or(1, LayerArray::head_size);
                for (o, &h) in out[..oc * n].iter_mut().zip(&self.head_a_blk[..oc * n]) {
                    *o = self.head_scale * h;
                }
            }
            Some(head) => {
                // head_scale scales the head's INPUT; the chain runs and its full
                // `out_channels × n` output is the conditioning rows.
                let in_ch = head.in_channels();
                let scaled = &mut self.head_scale_scratch[..in_ch * n];
                for (s, &h) in scaled.iter_mut().zip(&self.head_a_blk[..in_ch * n]) {
                    *s = self.head_scale * h;
                }
                let oc = head.out_channels();
                let produced = head.process_block(scaled, n); // [out_channels][n]
                out[..oc * n].copy_from_slice(&produced[..oc * n]);
            }
        }
    }

    /// Process a single mono sample, returning one output sample.
    ///
    /// Equivalent to a one-element [`Self::process_buffer`]; convenient for
    /// callers that are not buffer-oriented. Allocation-free.
    pub fn process_sample(&mut self, x: f32) -> f32 {
        // `input` is the raw mono sample (first array's layer input). The conditioning
        // is `condition_dsp(x)` when present, else `x` (NAMCore semantics). Route it
        // through the same `process_block_multi(n=1)` path the block kernel uses, so
        // per-sample ≡ block for the condition_dsp too; the (possibly multi-row,
        // `cond_ch`-wide) result lives in `cond_dsp_out`.
        let input = [x];
        let cond_ch = self.cond_out_ch;
        if let Some(cdsp) = &mut self.condition_dsp {
            cdsp.process_block_multi(&input, &mut self.cond_dsp_out[..cond_ch], 1);
        } else {
            self.cond_dsp_out[0] = x;
        }
        let n = self.arrays.len();
        if n == 0 {
            return self.head_scale * x;
        }

        // First array: layer input is the raw sample, condition is the `cond_ch`-wide
        // conditioning; the incoming head is silence of the array's head-accumulator
        // width (`head_in`).
        self.head_a[..self.head_in0].fill(0.0);
        {
            let hin = self.arrays[0].head_in();
            let ch = self.arrays[0].channels();
            let hs = self.arrays[0].head_size();
            self.arrays[0].process_sample(
                &input,
                &self.cond_dsp_out[..cond_ch],
                &self.head_a[..hin],
                &mut self.head_b[..hs],
                &mut self.sig_b[..ch],
            );
        }
        std::mem::swap(&mut self.head_a, &mut self.head_b);
        std::mem::swap(&mut self.sig_a, &mut self.sig_b);

        for i in 1..n {
            let in_w = self.arrays[i - 1].channels();
            let hin = self.arrays[i].head_in();
            let ch = self.arrays[i].channels();
            let hs = self.arrays[i].head_size();
            self.arrays[i].process_sample(
                &self.sig_a[..in_w],
                &self.cond_dsp_out[..cond_ch],
                &self.head_a[..hin],
                &mut self.head_b[..hs],
                &mut self.sig_b[..ch],
            );
            std::mem::swap(&mut self.head_a, &mut self.head_b);
            std::mem::swap(&mut self.sig_a, &mut self.sig_b);
        }

        // After the final swap, head_a holds the last array's head output.
        match &mut self.post_stack_head {
            None => self.head_scale * self.head_a[0],
            Some(head) => {
                let in_ch = head.in_channels();
                let scaled = &mut self.head_scale_scratch[..in_ch];
                for (s, &h) in scaled.iter_mut().zip(&self.head_a[..in_ch]) {
                    *s = self.head_scale * h;
                }
                head.process_sample(scaled)[0]
            }
        }
    }

    /// Reset all internal state to silence: the zero-filled history
    /// [`WaveNet::new`] starts from.
    ///
    /// Like `new`, this does not prewarm, so follow it with [`WaveNet::prewarm`] if
    /// the next samples should not be a startup transient. (On a [`crate::Model`],
    /// [`Model::reset`](crate::Model::reset) restores the settled state directly.)
    pub fn reset(&mut self) {
        for a in &mut self.arrays {
            a.reset();
        }
        if let Some(h) = &mut self.post_stack_head {
            h.reset();
        }
        if let Some(c) = &mut self.condition_dsp {
            c.reset_without_prewarm();
        }
        self.clear_carry();
    }

    /// Zero the per-sample carry buffers. They are overwritten before they are read,
    /// so this does not affect the output; it just leaves no stale audio behind.
    fn clear_carry(&mut self) {
        self.head_a.fill(0.0);
        self.head_b.fill(0.0);
        self.sig_a.fill(0.0);
        self.sig_b.fill(0.0);
    }

    /// Remember the current state, the nested `condition_dsp`'s included, as the
    /// settled state [`WaveNet::restore_settled`] returns to. Allocates; called once
    /// by [`crate::Model`] at construction, after the prewarm.
    pub(crate) fn capture_settled(&mut self) {
        for a in &mut self.arrays {
            a.capture_settled();
        }
        if let Some(h) = &mut self.post_stack_head {
            h.capture_settled();
        }
        if let Some(c) = &mut self.condition_dsp {
            c.capture_settled();
        }
        self.settled_captured = true;
    }

    /// Return to the state [`WaveNet::capture_settled`] saw. Copies only: no
    /// allocation, no forward pass.
    ///
    /// If nothing was ever captured (a raw [`WaveNet::new`] wrapped in a
    /// [`crate::Model`] by hand), it gets to the same state the long way instead:
    /// clear, then prewarm. Still allocation-free.
    pub(crate) fn restore_settled(&mut self) {
        if !self.settled_captured {
            self.reset();
            self.prewarm();
            return;
        }
        for a in &mut self.arrays {
            a.restore_settled();
        }
        if let Some(h) = &mut self.post_stack_head {
            h.restore_settled();
        }
        if let Some(c) = &mut self.condition_dsp {
            c.restore_settled();
        }
        self.clear_carry();
    }
}

/// Reject WaveNet features whose forward pass is not implemented yet, with a clear
/// [`Error::UnsupportedFeature`] (rather than silently mis-running). The per-layer A2
/// features (grouped convs, head1x1, bottleneck≠channels, all 8 FiLM sites, BLENDED
/// gating, non-sigmoid secondaries, inactive layer1x1) are fully supported by
/// [`Layer`], and the two top-level features — the post-stack head and the
/// `condition_dsp` (incl. a multi-channel-output one feeding `condition_size > 1`
/// arrays) — are now supported (their build paths consume/own their weights and run on
/// the hot path). The remaining unsupported cases, all rejected here or at their build
/// site: multi-channel input (`in_channels != 1`); within-array mixed gating; and a
/// post-stack head with `out_channels != 1` (rejected in its builder). The
/// `condition_size == condition_dsp` output-channel match is validated post-build in
/// [`WaveNet::new`] (it needs the built nested model's channel count).
fn check_unsupported_features(cfg: &WaveNetConfig) -> Result<(), Error> {
    if cfg.in_channels != 1 {
        return Err(Error::UnsupportedFeature("in_channels != 1".into()));
    }
    // A WaveNet with no layer-arrays would build, but every hot path treats the
    // empty-array case as a passthrough and ignores a configured post-stack head /
    // condition_dsp — i.e. silently wrong for a structurally-valid config. Reject it
    // so the runtime can rely on at least one array.
    if cfg.layers.is_empty() {
        return Err(Error::UnsupportedFeature(
            "WaveNet with no layer-arrays".into(),
        ));
    }
    for la in &cfg.layers {
        // The array builds one `Gating` from the uniform `gating_mode()`; a layer-array
        // mixing modes across its layers is still unsupported.
        let first = la.gating_mode();
        if la.gating_modes.iter().any(|&g| g != first) {
            return Err(Error::UnsupportedFeature("mixed gating modes".into()));
        }
    }
    Ok(())
}

/// Reject a config whose parts are not wired to anything, with
/// [`Error::UnsupportedFeature`]. The weight count cannot catch these: it takes each
/// width in the config at its word, so a file can carry exactly the weights its
/// config asks for and still not fit together.
///
/// - **The input chain.** The first array reads the model's input (mono, by
///   [`check_unsupported_features`]) and every later one reads the `channels` rows
///   the array before it puts out, so each `input_size` has to say so. Otherwise the
///   rechannel conv reads rows that are not there. NAMCore does not check this (its
///   `LayerArray::Process` hands the mismatched matrices to Eigen), so no file it
///   runs correctly is refused here. The matching check on `condition_size` is in
///   [`WaveNet::new`], which knows the conditioning width.
/// - **A FiLM on the head 1×1's output with no head 1×1.** NAMCore refuses the
///   pairing ("Do not use post-head 1x1 FiLM if there is no head 1x1"). Here the
///   FiLM's weights would be counted against a `head1x1.out_channels` that the
///   inactive 1×1 never applies, and the layer would then size the FiLM differently.
/// - **An array narrower or wider than the head output before it.** NAMCore requires
///   each later array's `channels` to equal the previous array's `head_size`. The
///   check that the head sums line up is in [`WaveNet::new`] and compares against
///   the width the head accumulates at (the bottleneck, or the head 1×1's output),
///   so with a bottleneck narrower than `channels` a file could pass that and still
///   be one NAMCore refuses.
/// - **A layer with no layer 1×1.** The bottleneck's output is then the residual as
///   it stands, so NAMCore requires `bottleneck == channels`, and refuses a
///   `layer1x1_post_film`, which would have nothing to condition. This crate used to
///   load both and compute something NAMCore has no output to compare with.
fn check_wiring(cfg: &WaveNetConfig) -> Result<(), Error> {
    let mut fed = cfg.in_channels;
    for (i, la) in cfg.layers.iter().enumerate() {
        if la.head1x1_post_film.active && !la.head1x1.active {
            return Err(Error::UnsupportedFeature(format!(
                "layer-array {i} has a head1x1_post_film but no active head1x1"
            )));
        }
        if !la.layer1x1.active {
            if la.bottleneck != la.channels {
                return Err(Error::UnsupportedFeature(format!(
                    "layer-array {i} has no active layer1x1, so its bottleneck ({}) must \
                     equal its channels ({})",
                    la.bottleneck, la.channels
                )));
            }
            if la.layer1x1_post_film.active {
                return Err(Error::UnsupportedFeature(format!(
                    "layer-array {i} has a layer1x1_post_film but no active layer1x1"
                )));
            }
        }
        if la.input_size != fed {
            let source = match i {
                0 => "the model's input channels".to_string(),
                _ => format!("channels of layer-array {}", i - 1),
            };
            return Err(Error::UnsupportedFeature(format!(
                "input_size of layer-array {i} ({}) != {source} ({fed})",
                la.input_size
            )));
        }
        if i > 0 {
            let head_size = cfg.layers[i - 1].head_size;
            if la.channels != head_size {
                return Err(Error::UnsupportedFeature(format!(
                    "channels of layer-array {i} ({}) != head_size of layer-array {} \
                     ({head_size})",
                    la.channels,
                    i - 1
                )));
            }
        }
        fed = la.channels;
    }
    Ok(())
}

/// Refuse a WaveNet whose `condition_dsp` is at another sample rate, with
/// [`Error::UnsupportedFeature`]. NAM Core refuses it as it parses the WaveNet's
/// config ("Condition DSP expected sample rate (..) doesn't match WaveNet expected
/// sample rate"). The nested model runs on the same audio as the WaveNet, so at
/// another rate it is a different filter, and nothing downstream would say so.
///
/// The two must state the same rate, or neither may state one. NAM Core compares
/// the two rates as they are, with unknown as a value of its own, so a rate stated
/// on one side only is a mismatch. That is stricter than its rule for a container's
/// submodel, where unknown matches anything. It also means the 48 kHz that
/// [`NamModel::expected_sample_rate`] assumes cannot stand in for a rate the file
/// leaves out: a `condition_dsp` that states 48 kHz under a WaveNet that states
/// nothing is refused, as NAM Core refuses it.
///
/// The nested side is the rate that model presents
/// ([`NamModel::resolved_sample_rate`]), which is the rate its file states for every
/// architecture but a Sequential: one that states none presents its children's, and
/// that is what NAM Core compares. (A Sequential is then refused as a
/// `condition_dsp` whatever its rate, when it comes to be built. This check stays
/// right for it all the same, and names a rate mismatch where there is one.)
///
/// Config arithmetic only, so it runs before the nested model is built. Each
/// `condition_dsp` is held to the WaveNet directly above it, and a WaveNet that is a
/// container's submodel to that container by the container's own check.
fn check_condition_dsp_sample_rate(model: &NamModel, cfg: &WaveNetConfig) -> Result<(), Error> {
    let Some(nested) = &cfg.condition_dsp else {
        return Ok(());
    };
    let (rate, nested_rate) = (model.known_sample_rate(), nested.resolved_sample_rate());
    if nested_rate != rate {
        let in_words = |rate: Option<f64>| match rate {
            Some(hz) => format!("{hz} Hz"),
            None => "none stated".to_owned(),
        };
        return Err(Error::UnsupportedFeature(format!(
            "condition_dsp has a different sample rate ({}) from its WaveNet ({})",
            in_words(nested_rate),
            in_words(rate)
        )));
    }
    Ok(())
}

/// A convolution with taps to place, as its config describes it.
struct TappedConv {
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    dilation: usize,
}

/// Every convolution in `cfg` that can reach back past the current sample: each
/// layer's dilated conv, each array's (possibly multi-tap, possibly dilated) head
/// rechannel, and the post-stack head's chain. These are the convs that keep input
/// history, `in_ch` rows of it each; every other conv in a WaveNet is a 1x1. The
/// nested `condition_dsp` is a model of its own and is not walked here.
///
/// Both size checks, [`receptive_field`] and [`history_floats`], read the config
/// through this, so they cannot disagree about which convs there are.
fn history_convs(cfg: &WaveNetConfig) -> impl Iterator<Item = TappedConv> + '_ {
    let arrays = cfg.layers.iter().flat_map(|la| {
        // As in `array_weight_count`: the dilated conv puts out both halves of a
        // gate, and the head rechannel reads the head accumulator.
        let mid = match la.gating_mode() {
            GatingMode::None => la.bottleneck,
            _ => la.bottleneck.saturating_mul(2),
        };
        let head_in = if la.head1x1.active {
            la.head1x1.out_channels.unwrap_or(la.channels)
        } else {
            la.bottleneck
        };
        let layers = la.kernel_sizes.iter().zip(&la.dilations);
        layers
            .map(move |(&kernel, &dilation)| TappedConv {
                in_ch: la.channels,
                out_ch: mid,
                kernel,
                dilation,
            })
            .chain(std::iter::once(TappedConv {
                in_ch: head_in,
                out_ch: la.head_size,
                kernel: la.head_kernel_size,
                dilation: la.head_dilation,
            }))
    });
    // The chain is `in_channels → channels → … → channels → out_channels`: every
    // conv but the first reads `channels` rows, every one but the last writes them.
    let head_in = cfg.layers.last().map_or(0, |la| la.head_size);
    let head = cfg.post_stack_head.iter().flat_map(move |h| {
        let last = h.kernel_sizes.len().saturating_sub(1);
        let convs = h.kernel_sizes.iter().enumerate();
        convs.map(move |(i, &kernel)| TappedConv {
            in_ch: if i == 0 { head_in } else { h.channels },
            out_ch: if i == last {
                h.out_channels
            } else {
                h.channels
            },
            kernel,
            dilation: 1,
        })
    });
    arrays.chain(head)
}

/// [`history_geometry`] for a conv out of a config, as a `Result`: `(hist_len, stride)`.
///
/// A conv with no input or no output channels is refused here, whatever its kernel.
/// It has no weights, so the weight count would leave its kernel size free (and the
/// width on its other side, such as an array's `head_size`), while it still walks
/// every tap for every sample and, with input channels, still keeps their history.
/// With both widths at least 1 a conv has at least `kernel` weights, so the file's
/// own length bounds the kernel.
fn conv_history(conv: &TappedConv) -> Result<(usize, usize), Error> {
    if conv.kernel == 0 {
        return Err(Error::UnsupportedFeature(
            "convolution kernel size must be >= 1".into(),
        ));
    }
    if conv.in_ch == 0 || conv.out_ch == 0 {
        return Err(Error::UnsupportedFeature(format!(
            "convolution with no channels ({} in, {} out)",
            conv.in_ch, conv.out_ch
        )));
    }
    history_geometry(conv.kernel, conv.dilation).ok_or(Error::ConfigTooLarge)
}

/// Receptive field implied by `config`: per layer `(kernel_size - 1)·dilation`,
/// plus `(head_kernel_size - 1)·head_dilation` per array for the (possibly multi-tap,
/// possibly dilated) head, plus `Σ(kernel - 1)` for the post-stack head. The
/// accumulator starts at `base`, which is `1` for a plain model and the nested
/// `condition_dsp`'s receptive field when one is present (NAMCore: prewarm =
/// `condition_dsp->PrewarmSamples()` instead of 1).
///
/// [`Error::ConfigTooLarge`] if the sum overflows or passes [`MAX_RECEPTIVE_FIELD`].
fn receptive_field(cfg: &WaveNetConfig, base: usize) -> Result<usize, Error> {
    let mut rf = base;
    for conv in history_convs(cfg) {
        let (hist_len, _) = conv_history(&conv)?;
        rf = rf.checked_add(hist_len).ok_or(Error::ConfigTooLarge)?;
    }
    if rf > MAX_RECEPTIVE_FIELD {
        return Err(Error::ConfigTooLarge);
    }
    Ok(rf)
}

/// How many `f32`s of convolution history building `model` allocates: for each conv
/// that keeps history, its input channels times the storage [`history_geometry`]
/// gives each of them, summed over the model, its nested `condition_dsp` and, for a
/// container or a Sequential, every submodel or child (all of them are built). An
/// LSTM keeps none. A Linear's is not counted: each tap of it is a weight in the
/// file, so unlike a dilation it cannot ask for more than the file itself holds.
///
/// Config arithmetic only: nothing is built. [`Error::ConfigTooLarge`] on overflow.
fn history_floats(model: &NamModel) -> Result<usize, Error> {
    let add = |a: usize, b: usize| a.checked_add(b).ok_or(Error::ConfigTooLarge);
    match &model.config {
        ModelConfig::Lstm(_) | ModelConfig::Linear(_) => Ok(0),
        ModelConfig::Slimmable(cfg) => cfg
            .submodels
            .iter()
            .try_fold(0, |total, sm| add(total, history_floats(&sm.model)?)),
        ModelConfig::Sequential(cfg) => cfg
            .models
            .iter()
            .try_fold(0, |total, child| add(total, history_floats(child)?)),
        ModelConfig::WaveNet(cfg) => {
            let mut total = match &cfg.condition_dsp {
                Some(nested) => history_floats(nested)?,
                None => 0,
            };
            for conv in history_convs(cfg) {
                let (_, stride) = conv_history(&conv)?;
                let floats = conv
                    .in_ch
                    .checked_mul(stride)
                    .ok_or(Error::ConfigTooLarge)?;
                total = add(total, floats)?;
            }
            Ok(total)
        }
    }
}

/// Refuse a `model` whose convolution history, over everything that building it
/// builds, is more than [`MAX_HISTORY_FLOATS`]. Called before anything is allocated:
/// by [`WaveNet::new`] for a WaveNet and what is nested in it, and by
/// [`Model::from_nam`](crate::Model::from_nam) for a container or a Sequential, where
/// the budget is shared between the submodels or the children.
pub(crate) fn check_history_budget(model: &NamModel) -> Result<(), Error> {
    if history_floats(model)? > MAX_HISTORY_FLOATS {
        return Err(Error::ConfigTooLarge);
    }
    Ok(())
}

/// Number of weights one layer-array consumes from the flat blob, in exactly
/// [`build_array`]'s `take` order. This is the **single arithmetic source** for the
/// weight layout: [`expected_weight_count`] sums it across arrays for the up-front
/// validation, and [`build_array`] asserts it consumes precisely this many, so the
/// count formula and the consumption order cannot silently drift apart.
fn array_weight_count(la: &LayerArrayConfig) -> Result<usize, Error> {
    let mul = |a: usize, b: usize| a.checked_mul(b).ok_or(Error::ConfigTooLarge);
    let add = |a: usize, b: usize| a.checked_add(b).ok_or(Error::ConfigTooLarge);

    let gated = la.gating_mode() != GatingMode::None;
    let mid = if gated {
        mul(2, la.bottleneck)?
    } else {
        la.bottleneck
    };
    let head1x1_out = la.head1x1.out_channels.unwrap_or(la.channels);
    let cond = la.condition_size;

    // Grouped Conv1d weight count: out*in*kernel/groups (compact). Caller adds bias.
    // The block-diagonal layout needs `out` and `in` each divisible by `groups`
    // (NAMCore's `% groups` precondition); reject a non-dividing config here as a
    // clean `Err` rather than letting `Conv1d::new_grouped` assert-panic at build.
    // (`groups >= 1` is already guaranteed by `normalize`, so no divide-by-zero.)
    let conv_w = |out: usize, in_ch: usize, k: usize, groups: usize| -> Result<usize, Error> {
        if out % groups != 0 || in_ch % groups != 0 {
            return Err(Error::UnsupportedFeature(format!(
                "grouped conv: out ({out}) and in ({in_ch}) must both be divisible by groups ({groups})"
            )));
        }
        Ok(mul(mul(out, in_ch)?, k)? / groups)
    };
    // FiLM: out_rows = (shift?2:1)*input_dim; weights out_rows*cond/groups + out_rows bias.
    let film = |f: &crate::model::FilmConfig, input_dim: usize| -> Result<usize, Error> {
        if !f.active {
            return Ok(0);
        }
        let out_rows = if f.shift {
            mul(2, input_dim)?
        } else {
            input_dim
        };
        add(conv_w(out_rows, cond, 1, f.groups)?, out_rows)
    };

    let mut total = mul(la.channels, la.input_size)?; // rechannel (no bias)

    for &k in &la.kernel_sizes {
        let conv = add(conv_w(mid, la.channels, k, la.groups_input)?, mid)?;
        let mixin = conv_w(mid, cond, 1, la.groups_input_mixin)?; // no bias
        let mut layer = add(conv, mixin)?;
        if la.layer1x1.active {
            let l = add(
                conv_w(la.channels, la.bottleneck, 1, la.layer1x1.groups)?,
                la.channels,
            )?;
            layer = add(layer, l)?;
        }
        if la.head1x1.active {
            let h = add(
                conv_w(head1x1_out, la.bottleneck, 1, la.head1x1.groups)?,
                head1x1_out,
            )?;
            layer = add(layer, h)?;
        }
        // 8 FiLMs in NAMCore order.
        layer = add(layer, film(&la.conv_pre_film, la.channels)?)?;
        layer = add(layer, film(&la.conv_post_film, mid)?)?;
        layer = add(layer, film(&la.input_mixin_pre_film, cond)?)?;
        layer = add(layer, film(&la.input_mixin_post_film, mid)?)?;
        layer = add(layer, film(&la.activation_pre_film, mid)?)?;
        layer = add(layer, film(&la.activation_post_film, la.bottleneck)?)?;
        layer = add(layer, film(&la.layer1x1_post_film, la.channels)?)?;
        layer = add(layer, film(&la.head1x1_post_film, head1x1_out)?)?;
        total = add(total, layer)?;
    }

    // head rechannel reads head_in rows.
    let head_in = if la.head1x1.active {
        head1x1_out
    } else {
        la.bottleneck
    };
    total = add(
        total,
        mul(mul(la.head_size, head_in)?, la.head_kernel_size)?,
    )?;
    if la.head_bias {
        total = add(total, la.head_size)?;
    }
    Ok(total)
}

/// Weights one post-stack head consumes from the flat blob, in NAMCore conv-chain
/// order. Conv `i` is `[out][in][k]` + `[out]` bias; in/out follow the chain
/// `in_channels → channels → … → channels → out_channels`. `in_channels` is the
/// last layer-array's `head_size`.
fn post_stack_head_weight_count(
    head: &crate::model::PostStackHeadConfig,
    in_channels: usize,
) -> Result<usize, Error> {
    let mul = |a: usize, b: usize| a.checked_mul(b).ok_or(Error::ConfigTooLarge);
    let add = |a: usize, b: usize| a.checked_add(b).ok_or(Error::ConfigTooLarge);
    if head.kernel_sizes.is_empty() {
        return Err(Error::UnsupportedFeature(
            "post-stack head with no convs".into(),
        ));
    }
    let n = head.kernel_sizes.len();
    let mut total = 0usize;
    let mut cin = in_channels;
    for (i, &k) in head.kernel_sizes.iter().enumerate() {
        let cout = if i + 1 == n {
            head.out_channels
        } else {
            head.channels
        };
        total = add(total, add(mul(mul(cout, cin)?, k)?, cout)?)?; // weights + bias
        cin = cout;
    }
    Ok(total)
}

/// Number of `f32`s `config` implies in the flat weight blob, including the final
/// `head_scale`.
///
/// Uses checked arithmetic: an absurd or adversarial config whose dimensions overflow
/// `usize` returns [`Error::ConfigTooLarge`] rather than panicking (debug) or wrapping
/// to a wrong, small count (release).
fn expected_weight_count(cfg: &WaveNetConfig) -> Result<usize, Error> {
    let add = |a: usize, b: usize| a.checked_add(b).ok_or(Error::ConfigTooLarge);
    let mut total = 0usize;
    for la in &cfg.layers {
        total = add(total, array_weight_count(la)?)?;
    }
    if let Some(head) = &cfg.post_stack_head {
        let in_ch = cfg.layers.last().map_or(0, |la| la.head_size);
        total = add(total, post_stack_head_weight_count(head, in_ch)?)?;
    }
    add(total, 1) // head_scale
}

/// Build the post-stack head, consuming its convs from the flat blob in NAMCore
/// chain order (matching [`post_stack_head_weight_count`]): conv `i` reads
/// `[out][in][k]` weights then `[out]` bias, with `in/out` following
/// `in_channels → channels → … → channels → out_channels`. Each conv has dilation 1
/// and bias.
fn build_post_stack_head(
    r: &mut Reader,
    hc: &crate::model::PostStackHeadConfig,
    in_channels: usize,
) -> Result<PostStackHead, Error> {
    if hc.out_channels != 1 {
        return Err(Error::UnsupportedFeature(
            "post-stack head out_channels != 1".into(),
        ));
    }
    let n = hc.kernel_sizes.len();
    let activation = Activation::from_spec(&hc.activation)?;
    let mut convs = Vec::with_capacity(n);
    let mut cin = in_channels;
    for (i, &k) in hc.kernel_sizes.iter().enumerate() {
        let cout = if i + 1 == n {
            hc.out_channels
        } else {
            hc.channels
        };
        let w = r.take(cout * cin * k);
        let b = r.take(cout);
        convs.push((activation, Conv1d::new(cin, cout, k, 1, w, Some(b))));
        cin = cout;
    }
    Ok(PostStackHead::new(convs, in_channels, hc.out_channels))
}

fn build_array(r: &mut Reader, la: &LayerArrayConfig) -> Result<LayerArray, Error> {
    let mode = la.gating_mode();
    let gated = mode != GatingMode::None;
    let mid = if gated {
        2 * la.bottleneck
    } else {
        la.bottleneck
    };
    let head1x1_out = la.head1x1.out_channels.unwrap_or(la.channels);
    let cond = la.condition_size;

    // FiLM site descriptors in NAMCore order: (config, input_dim).
    let film_sites = [
        (&la.conv_pre_film, la.channels),
        (&la.conv_post_film, mid),
        (&la.input_mixin_pre_film, cond),
        (&la.input_mixin_post_film, mid),
        (&la.activation_pre_film, mid),
        (&la.activation_post_film, la.bottleneck),
        (&la.layer1x1_post_film, la.channels),
        (&la.head1x1_post_film, head1x1_out),
    ];
    let film_shift: [bool; 8] = std::array::from_fn(|i| film_sites[i].0.shift);
    let film_groups: [usize; 8] = std::array::from_fn(|i| film_sites[i].0.groups);

    let before = r.remaining();
    let rechannel_w = r.take(la.channels * la.input_size);
    let mut layers = Vec::with_capacity(la.dilations.len());
    for (i, &d) in la.dilations.iter().enumerate() {
        let k = la.kernel_sizes[i];
        let primary = Activation::from_spec(&la.activations[i])?;
        // A gate's activation, resolved only for a layer that has a gate. The
        // parser puts the Sigmoid default on a layer without one, where NAM Core
        // does not read the key; nothing runs it there.
        let secondary = match (la.gating_modes[i], &la.secondary_activations[i]) {
            (GatingMode::None, _) => Activation::Sigmoid,
            (_, ActivationSpec::Unsupported(value)) => {
                return Err(Error::UnsupportedFeature(format!(
                    "secondary_activation: {value}"
                )))
            }
            (_, spec) => Activation::from_spec(spec)?,
        };

        // Per-layer weights, consumed in NAMCore `set_weights_` order.
        let conv_w = r.take(mid * la.channels * k / la.groups_input);
        let conv_b = r.take(mid);
        let mix_w = r.take(mid * cond / la.groups_input_mixin);
        let (layer1x1_w, layer1x1_b) = if la.layer1x1.active {
            let w = r.take(la.channels * la.bottleneck / la.layer1x1.groups);
            let b = r.take(la.channels);
            (Some(w), Some(b))
        } else {
            (None, None)
        };
        let (head1x1_w, head1x1_b) = if la.head1x1.active {
            let w = r.take(head1x1_out * la.bottleneck / la.head1x1.groups);
            let b = r.take(head1x1_out);
            (Some(w), Some(b))
        } else {
            (None, None)
        };
        let mut films: [Option<(Vec<f32>, Vec<f32>)>; 8] = Default::default();
        for (j, (f, input_dim)) in film_sites.iter().enumerate() {
            if f.active {
                let out_rows = if f.shift { 2 * input_dim } else { *input_dim };
                let w = r.take(out_rows * cond / f.groups);
                let b = r.take(out_rows);
                films[j] = Some((w, b));
            }
        }

        let gating = Gating::new(mode, primary, secondary, la.bottleneck);
        layers.push(Layer::new(
            LayerDims {
                channels: la.channels,
                bottleneck: la.bottleneck,
                condition_size: cond,
                kernel: k,
                dilation: d,
                groups_input: la.groups_input,
                groups_input_mixin: la.groups_input_mixin,
                layer1x1_groups: la.layer1x1.groups,
                head1x1_groups: la.head1x1.groups,
                head1x1_out: if la.head1x1.active {
                    Some(head1x1_out)
                } else {
                    None
                },
                film_shift,
                film_groups,
            },
            gating,
            LayerWeights {
                conv_w,
                conv_b,
                mix_w,
                layer1x1_w,
                layer1x1_b,
                head1x1_w,
                head1x1_b,
                films,
            },
        ));
    }

    // Head accumulator / head-rechannel input width: uniform across an array's layers.
    let head_in = layers[0].head_contrib_width();
    debug_assert!(
        layers.iter().all(|l| l.head_contrib_width() == head_in),
        "layers in one array must share head-contribution width"
    );

    let head_w = r.take(la.head_size * head_in * la.head_kernel_size);
    let head_b = if la.head_bias {
        Some(r.take(la.head_size))
    } else {
        None
    };

    // Self-check: this array must have consumed exactly what the single count source
    // claims. Fires immediately (and locally) if a future edit changes the `take`
    // order here without updating `array_weight_count`, or vice versa.
    debug_assert_eq!(
        before - r.remaining(),
        array_weight_count(la)?,
        "build_array consumption drifted from array_weight_count"
    );

    Ok(LayerArray::new(
        la.input_size,
        la.channels,
        head_in,
        la.head_size,
        la.head_kernel_size,
        la.head_dilation,
        rechannel_w,
        layers,
        head_w,
        head_b,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Build a normalized LayerArrayConfig for tests via the parser (keeps it honest).
    fn mk_layer(json: serde_json::Value) -> crate::model::LayerArrayConfig {
        let raw: crate::model::RawLayerArrayConfig = serde_json::from_value(json).unwrap();
        raw.normalize().unwrap()
    }

    // 1 array, 1 layer, 1 channel, ReLU. Weight order:
    // rechannel=1, conv_w=2, conv_b=0.5, mix_w=1, one_w=3, one_b=0.1,
    // head_rechannel=0.5, head_scale=10.
    const TINY: &str = r#"{
        "version": "0.5.4",
        "architecture": "WaveNet",
        "config": {
            "layers": [{
                "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
                "kernel_size": 1, "dilations": [1], "activation": "ReLU",
                "gated": false, "head_bias": false
            }],
            "head": null, "head_scale": 10.0
        },
        "weights": [1.0, 2.0, 0.5, 1.0, 3.0, 0.1, 0.5, 10.0]
    }"#;

    const TINY_HEAD: &str = r#"{
        "version":"0.6.0","architecture":"WaveNet","config":{
            "layers":[{"input_size":1,"condition_size":1,"channels":1,"head_size":1,
                "kernel_size":1,"dilations":[1],"activation":"ReLU",
                "gated":false,"head_bias":false}],
            "head":{"channels":1,"out_channels":1,"kernel_sizes":[1],"activation":"ReLU"},
            "head_scale":2.0},
        "weights":[]}"#;

    #[test]
    fn receptive_field_includes_condition_dsp_prewarm() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/condition_dsp_mono.nam");
        let json = std::fs::read_to_string(path).expect("condition_dsp_mono.nam");
        let model = NamModel::from_json_str(&json).expect("parse");
        let cfg = match &model.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        // Expected: nested condition_dsp rf + Σ array rf-terms (+ head, none here).
        let nested = crate::Model::from_nam(cfg.condition_dsp.as_ref().unwrap()).unwrap();
        let mut want = nested.receptive_field();
        for la in &cfg.layers {
            for (k, &d) in la.kernel_sizes.iter().zip(&la.dilations) {
                want += (k - 1) * d;
            }
            want += (la.head_kernel_size - 1) * la.head_dilation;
        }
        assert_eq!(WaveNet::new(&model).unwrap().receptive_field(), want);
    }

    #[test]
    fn condition_dsp_block_equals_per_sample() {
        // The mono condition_dsp fixture: block path must equal the per-sample path,
        // proving the conditioning replacement is applied consistently across both.
        // Absolute parity is covered by the parity suite.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/condition_dsp_mono.nam");
        let json = std::fs::read_to_string(path).expect("condition_dsp_mono.nam");
        let model = NamModel::from_json_str(&json).expect("parse");

        let len = MAX_BLOCK + 173;
        let signal: Vec<f32> = (0..len).map(|i| (i as f32 * 0.017).sin() * 0.4).collect();

        let mut per_sample = WaveNet::new(&model).unwrap();
        let want: Vec<f32> = signal
            .iter()
            .map(|&x| per_sample.process_sample(x))
            .collect();
        let mut block = WaveNet::new(&model).unwrap();
        let mut got = signal.clone();
        block.process_buffer(&mut got);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "sample {i}: block {g}, per-sample {w}"
            );
        }
    }

    #[test]
    fn condition_dsp_model_builds() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/condition_dsp_mono.nam");
        let json = std::fs::read_to_string(path).expect("condition_dsp_mono.nam");
        let model = NamModel::from_json_str(&json).expect("parse");
        let wn = WaveNet::new(&model).expect("condition_dsp model builds");
        assert!(
            wn.has_condition_dsp(),
            "nested condition_dsp must be present"
        );
    }

    #[test]
    fn multi_channel_condition_dsp_builds_and_block_equals_per_sample() {
        // The `wavenet_condition_dsp.nam` example feeds arrays with `condition_size == 3`,
        // fed by a nested WaveNet emitting 3 output channels. It MUST build (no rejection)
        // and the block path must equal the per-sample path, proving the N-wide
        // conditioning is applied consistently across both. Absolute parity vs the oracle
        // is covered by the parity suite.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/wavenet_condition_dsp.nam");
        let json = std::fs::read_to_string(path).expect("wavenet_condition_dsp.nam");
        let model = NamModel::from_json_str(&json).expect("parse condition_dsp model");

        let len = MAX_BLOCK + 173;
        let signal: Vec<f32> = (0..len).map(|i| (i as f32 * 0.017).sin() * 0.4).collect();

        let mut per_sample = WaveNet::new(&model).expect("multi-channel condition_dsp builds");
        assert!(per_sample.has_condition_dsp());
        let want: Vec<f32> = signal
            .iter()
            .map(|&x| per_sample.process_sample(x))
            .collect();
        let mut block = WaveNet::new(&model).unwrap();
        let mut got = signal.clone();
        block.process_buffer(&mut got);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "sample {i}: block {g}, per-sample {w}"
            );
        }
    }

    #[test]
    fn weight_count_includes_post_stack_head() {
        let model0 = NamModel::from_json_str(TINY_HEAD).unwrap();
        let cfg = match &model0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        assert_eq!(expected_weight_count(cfg).unwrap(), 10);
    }

    #[test]
    fn post_stack_head_no_longer_rejected() {
        let model0 = NamModel::from_json_str(TINY_HEAD).unwrap();
        let cfg = match &model0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        // Fill exact weight count (computed by expected_weight_count after Task 4).
        let n = expected_weight_count(cfg).unwrap();
        let model = NamModel {
            version: "0.6.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg.clone()),
            weights: vec![0.0; n],
            sample_rate: None,
            metadata: None,
        };
        // The build must NOT fail with the old post-stack-head guard.
        match WaveNet::new(&model) {
            Err(Error::UnsupportedFeature(f)) if f.contains("post-stack head") => {
                panic!("post-stack head should no longer be guarded");
            }
            _ => {} // ok (builds, or fails for another reason until Tasks 3-5 land)
        }
    }

    #[test]
    fn receptive_field_includes_post_stack_head_kernels() {
        // Array: kernel 3, dilations [1,2] -> array rf-term = (3-1)*1+(3-1)*2 = 6.
        // head kernel 1 -> +0. Post-stack head kernels [16, 1] -> +15+0 = 15.
        // total rf = 1 + 6 + 0 + 15 = 22.
        let json = r#"{
            "version":"0.6.0","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":1,"head_size":1,
                    "kernel_size":3,"dilations":[1,2],"activation":"ReLU",
                    "gated":false,"head_bias":false}],
                "head":{"channels":2,"out_channels":1,"kernel_sizes":[16,1],"activation":"ReLU"},
                "head_scale":1.0},
            "weights":[]}"#;
        let model0 = NamModel::from_json_str(json).unwrap();
        let cfg = match &model0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        let n = expected_weight_count(cfg).unwrap();
        let model = NamModel {
            version: "0.6.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg.clone()),
            weights: vec![0.0; n],
            sample_rate: None,
            metadata: None,
        };
        assert_eq!(WaveNet::new(&model).unwrap().receptive_field(), 22);
    }

    #[test]
    fn post_stack_head_forward_matches_hand_computed() {
        // TINY array weights produce final_head=1.0 for x=0.5 (see TINY test).
        // head_scale=2.0 scales head input to 2.0; ReLU head conv w=3,b=0.5 -> 6.5.
        // Weight blob order: [array(7), post_head_conv_w(1), post_head_conv_b(1), head_scale(1)]
        let json = r#"{
            "version":"0.6.0","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":1,"head_size":1,
                    "kernel_size":1,"dilations":[1],"activation":"ReLU",
                    "gated":false,"head_bias":false}],
                "head":{"channels":1,"out_channels":1,"kernel_sizes":[1],"activation":"ReLU"},
                "head_scale":2.0},
            "weights":[1.0, 2.0, 0.5, 1.0, 3.0, 0.1, 0.5, 3.0, 0.5, 2.0]}"#;
        let model = NamModel::from_json_str(json).unwrap();
        let mut wn = WaveNet::new(&model).unwrap();
        let mut buf = [0.5_f32];
        wn.process_buffer(&mut buf);
        assert!((buf[0] - 6.5).abs() < 1e-5, "got {}", buf[0]);

        // And the per-sample path agrees with the block path.
        let mut wn2 = WaveNet::new(&model).unwrap();
        let got = wn2.process_sample(0.5);
        assert!((got - 6.5).abs() < 1e-5, "per-sample got {}", got);
    }

    #[test]
    fn post_stack_head_multichannel_out_rejected() {
        let json = r#"{
            "version":"0.6.0","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":1,"head_size":1,
                    "kernel_size":1,"dilations":[1],"activation":"ReLU",
                    "gated":false,"head_bias":false}],
                "head":{"channels":2,"out_channels":2,"kernel_sizes":[1],"activation":"ReLU"},
                "head_scale":1.0},
            "weights":[]}"#;
        let model0 = NamModel::from_json_str(json).unwrap();
        let cfg = match &model0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        let n = expected_weight_count(cfg).unwrap();
        let model = NamModel {
            version: "0.6.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg.clone()),
            weights: vec![0.0; n],
            sample_rate: None,
            metadata: None,
        };
        assert!(matches!(
            WaveNet::new(&model),
            Err(Error::UnsupportedFeature(f)) if f.contains("out_channels != 1")
        ));
    }

    #[test]
    fn post_stack_head_builds_and_consumes_exact_weights() {
        let model0 = NamModel::from_json_str(TINY_HEAD).unwrap();
        let cfg = match &model0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        let n = expected_weight_count(cfg).unwrap(); // 10
        let weights: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let model = NamModel {
            version: "0.6.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg.clone()),
            weights,
            sample_rate: None,
            metadata: None,
        };
        assert!(WaveNet::new(&model).is_ok(), "post-stack head model builds");
    }

    #[test]
    fn default_path_unchanged_baseline() {
        // No post-stack head, no condition_dsp: output = head_scale * final_head.
        // TINY: x=0.5 -> out=10.0 (pinned in tiny_model_matches_hand_computed_forward).
        let model = NamModel::from_json_str(TINY).unwrap();
        let mut wn = WaveNet::new(&model).unwrap();
        let mut buf = [0.5_f32];
        wn.process_buffer(&mut buf);
        assert!((buf[0] - 10.0).abs() < 1e-5, "got {}", buf[0]);
        // And the config really has neither feature.
        let cfg = match &model.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        assert!(cfg.post_stack_head.is_none());
        assert!(cfg.condition_dsp.is_none());
    }

    #[test]
    fn tiny_model_matches_hand_computed_forward() {
        let model = NamModel::from_json_str(TINY).unwrap();
        let mut wn = WaveNet::new(&model).unwrap();

        // x=0.5, cond=0.5: z = 2*0.5 + 0.5 + 1*0.5 = 2.0 ; relu=2.0
        // head = 0.5*2.0 = 1.0 ; out = head_scale * 1.0 = 10.0
        let mut buf = [0.5_f32];
        wn.process_buffer(&mut buf);
        assert!((buf[0] - 10.0).abs() < 1e-5, "got {}", buf[0]);
    }

    #[test]
    fn array_weight_count_includes_a2_subblocks() {
        // channels=4, bottleneck=2, condition=1, GATED (mid=2*bn=4), kernel 3 x1 layer,
        // head_size=1 head_kernel=1 no head_bias, groups all 1, head1x1 active out=3,
        // layer1x1 active, conv_post_film (shift) + activation_post_film (no shift) active.
        // Per-layer weights (NAMCore order):
        //   conv:     mid*channels*k + mid          = 4*4*3 + 4   = 52
        //   mixin:    mid*condition                 = 4*1         = 4
        //   layer1x1: channels*bottleneck + channels= 4*2 + 4     = 12
        //   head1x1:  head1x1_out*bottleneck + out   = 3*2 + 3     = 9
        //   conv_post_film: shift -> out_rows=2*mid=8; 8*condition + 8 = 8+8 = 16
        //   activation_post_film: no shift -> out_rows=bottleneck=2; 2*1 + 2 = 4
        // rechannel: channels*input = 4*1 = 4
        // head_rechannel: head_size*head_in*head_k = 1*3*1 = 3 (head_in=head1x1_out=3, no bias)
        // array total = 4 + (52+4+12+9+16+4) + 3 = 4 + 97 + 3 = 104
        let la = mk_layer(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 4, "bottleneck": 2,
            "kernel_sizes": [3], "dilations": [1],
            "activation": [{"type":"Tanh"}],
            "gating_mode": ["gated"],
            "layer1x1": {"active": true, "groups": 1},
            "head1x1": {"active": true, "out_channels": 3, "groups": 1},
            "head": {"out_channels": 1, "kernel_size": 1, "bias": false},
            "conv_post_film": {"active": true, "shift": true, "groups": 1},
            "activation_post_film": {"active": true, "shift": false, "groups": 1}
        }));
        assert_eq!(array_weight_count(&la).unwrap(), 104);
    }

    #[test]
    fn receptive_field_sums_dilated_taps() {
        // rf = 1 + Σ(k-1)·d + Σ(head_kernel_size-1)·head_dilation over all arrays. Here
        // the head kernel is 1 so its term vanishes; mirrors the reference model:
        // kernel 3, dilations [1,2] then [8].
        let cfg = WaveNetConfig {
            layers: vec![
                mk_layer(serde_json::json!({
                    "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
                    "kernel_size": 3, "dilations": [1, 2], "activation": "Tanh",
                    "gated": false, "head_bias": false
                })),
                mk_layer(serde_json::json!({
                    "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
                    "kernel_size": 3, "dilations": [8], "activation": "Tanh",
                    "gated": false, "head_bias": false
                })),
            ],
            post_stack_head: None,
            head_scale: 1.0,
            in_channels: 1,
            condition_dsp: None,
        };
        // (3-1)*1 + (3-1)*2 + (3-1)*8 = 2 + 4 + 16 = 22, + 1 = 23.
        assert_eq!(receptive_field(&cfg, 1).unwrap(), 23);

        // TINY (kernel 1, dilation 1) reaches back over no past samples: rf = 1.
        let model = NamModel::from_json_str(TINY).unwrap();
        assert_eq!(WaveNet::new(&model).unwrap().receptive_field(), 1);
    }

    /// The two nested-head arrays of NAM Core's `test_layer_head_config.cpp`
    /// (v0.6.0): a 3-tap head over one kernel-1 layer. NAM Core asserts that the array
    /// reaches back 2 samples with `head_dilation` absent and 6 with
    /// `head_dilation: 3`. The receptive field here counts the current sample as well.
    #[test]
    fn receptive_field_counts_the_head_dilation() {
        let rf = |head: serde_json::Value| {
            let model = wavenet_model(vec![mk_layer(serde_json::json!({
                "input_size": 1, "condition_size": 1, "head": head, "channels": 2,
                "kernel_size": 1, "dilations": [1], "activation": "ReLU"
            }))]);
            receptive_field(wavenet_cfg(&model), 1).unwrap()
        };
        let undilated = serde_json::json!({"out_channels": 1, "kernel_size": 3, "bias": true});
        let dilated = serde_json::json!({
            "out_channels": 1, "kernel_size": 3, "head_dilation": 3, "bias": true
        });
        assert_eq!(rf(undilated), 1 + 2);
        assert_eq!(rf(dilated), 1 + 6);
    }

    #[test]
    fn reset_restores_from_fresh_result() {
        let model = NamModel::from_json_str(TINY).unwrap();
        let mut wn = WaveNet::new(&model).unwrap();
        let mut warm = [0.3_f32, -0.7, 0.2];
        wn.process_buffer(&mut warm);
        wn.reset();
        let mut a = [0.5_f32];
        wn.process_buffer(&mut a);
        assert!((a[0] - 10.0).abs() < 1e-5, "got {}", a[0]);
    }

    #[test]
    fn wrong_weight_count_is_rejected() {
        let bad = TINY.replace(
            "[1.0, 2.0, 0.5, 1.0, 3.0, 0.1, 0.5, 10.0]",
            "[1.0, 2.0, 0.5, 1.0, 3.0, 0.1, 0.5]",
        );
        let model = NamModel::from_json_str(&bad).unwrap();
        match WaveNet::new(&model) {
            Err(Error::WeightCountMismatch { expected, found }) => {
                assert_eq!(expected, 8);
                assert_eq!(found, 7);
            }
            other => panic!("expected WeightCountMismatch, got {other:?}"),
        }
    }

    /// A structurally valid config whose dimensions overflow `usize` must return
    /// `ConfigTooLarge`, not panic (debug) or wrap to a wrong count (release).
    ///
    /// The planted `2^32 - 1` still parses into a 32-bit `usize`, so the test holds
    /// on every target: the weight count overflows on 32-bit and 64-bit alike.
    #[test]
    fn absurd_dimensions_error_instead_of_overflowing() {
        let json = TINY.replace("\"channels\": 1", "\"channels\": 4294967295");
        let model = NamModel::from_json_str(&json).unwrap();
        assert!(matches!(WaveNet::new(&model), Err(Error::ConfigTooLarge)));
    }

    /// Pins the weight-count invariant `take` relies on: `expected_weight_count` must
    /// equal exactly what `build_array` (+ head_scale) consumes, across config shapes.
    /// Building with that many weights succeeds (and the `debug_assert` in `new` fires
    /// if consumption drifts below it); one fewer / one more is a count mismatch.
    #[test]
    fn weight_count_matches_consumption_across_shapes() {
        let layer_sets: Vec<Vec<crate::model::LayerArrayConfig>> = vec![
            vec![mk_layer(serde_json::json!({
                "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
                "kernel_size": 1, "dilations": [1], "activation": "Tanh",
                "gated": false, "head_bias": false
            }))],
            vec![mk_layer(serde_json::json!({
                "input_size": 1, "condition_size": 1, "channels": 2, "head_size": 1,
                "kernel_size": 3, "dilations": [1, 2], "activation": "Tanh",
                "gated": false, "head_bias": false
            }))],
            vec![mk_layer(serde_json::json!({
                "input_size": 1, "condition_size": 1, "channels": 4, "head_size": 2,
                "kernel_size": 3, "dilations": [1, 2, 4], "activation": "Tanh",
                "gated": true, "head_bias": false
            }))], // gated
            vec![mk_layer(serde_json::json!({
                "input_size": 1, "condition_size": 1, "channels": 3, "head_size": 1,
                "kernel_size": 3, "dilations": [1], "activation": "Tanh",
                "gated": false, "head_bias": true
            }))], // head_bias
            // two arrays: the second takes the first's channels as its input_size,
            // and the first's head_size must equal the second's channels (the
            // head-carry invariant guarded in `WaveNet::new`).
            vec![
                mk_layer(serde_json::json!({
                    "input_size": 1, "condition_size": 1, "channels": 4, "head_size": 2,
                    "kernel_size": 3, "dilations": [1, 2], "activation": "Tanh",
                    "gated": false, "head_bias": false
                })),
                mk_layer(serde_json::json!({
                    "input_size": 4, "condition_size": 1, "channels": 2, "head_size": 1,
                    "kernel_size": 3, "dilations": [1], "activation": "Tanh",
                    "gated": true, "head_bias": true
                })),
            ],
        ];
        for layers in layer_sets {
            let cfg = WaveNetConfig {
                layers,
                post_stack_head: None,
                head_scale: 1.0,
                in_channels: 1,
                condition_dsp: None,
            };
            let n = expected_weight_count(&cfg).unwrap();
            let mk_model = |count: usize| NamModel {
                version: "0".into(),
                architecture: "WaveNet".into(),
                config: crate::model::ModelConfig::WaveNet(cfg.clone()),
                weights: vec![0.0; count],
                sample_rate: None,
                metadata: None,
            };
            // Build via `new_conditioning`: this pins the weight-count *consumption*
            // invariant across shapes, including multi-output ones (head_size > 1 with
            // no post-stack head), which the mono `new` rightly rejects. Both share the
            // same build/weight-accounting path, so the count check is identical.
            assert!(
                WaveNet::new_conditioning(&mk_model(n)).is_ok(),
                "exact count n={n}"
            );
            assert!(matches!(
                WaveNet::new_conditioning(&mk_model(n - 1)),
                Err(Error::WeightCountMismatch { .. })
            ));
            assert!(matches!(
                WaveNet::new_conditioning(&mk_model(n + 1)),
                Err(Error::WeightCountMismatch { .. })
            ));
        }
    }

    /// Build a `NamModel` wrapping a `WaveNetConfig` with the given layers (no
    /// post-stack head / condition_dsp), padded with as many zero weights as it claims
    /// to need so the build reaches the validation under test rather than failing on a
    /// weight-count mismatch first.
    fn wavenet_model(layers: Vec<crate::model::LayerArrayConfig>) -> NamModel {
        let cfg = WaveNetConfig {
            layers,
            post_stack_head: None,
            head_scale: 1.0,
            in_channels: 1,
            condition_dsp: None,
        };
        let count = expected_weight_count(&cfg).unwrap_or(1);
        NamModel {
            version: "0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg),
            weights: vec![0.0; count],
            sample_rate: None,
            metadata: None,
        }
    }

    #[test]
    fn empty_layers_is_rejected() {
        // A WaveNet with no arrays would build but every hot path is a passthrough
        // that ignores a post-stack head / condition_dsp — reject it at build time.
        let model = wavenet_model(vec![]);
        assert!(matches!(
            WaveNet::new(&model),
            Err(Error::UnsupportedFeature(f)) if f.contains("no layer-arrays")
        ));
    }

    #[test]
    fn top_level_multi_output_is_rejected_but_allowed_when_nested() {
        // A single array with head_size 2 and no post-stack head emits 2 channels;
        // the mono `process_buffer` would silently keep only row 0. The top-level
        // `new` must reject it, while `new_conditioning` (the nested cdsp path) accepts
        // it — there the 2 rows become the parent's conditioning.
        let layers = vec![mk_layer(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 2, "head_size": 2,
            "kernel_size": 1, "dilations": [1], "activation": "Tanh",
            "gated": false, "head_bias": false
        }))];
        let model = wavenet_model(layers);
        assert!(matches!(
            WaveNet::new(&model),
            Err(Error::UnsupportedFeature(f)) if f.contains("mono-output")
        ));
        assert!(
            WaveNet::new_conditioning(&model).is_ok(),
            "multi-output is valid for a nested condition_dsp"
        );
    }

    #[test]
    fn non_divisible_groups_is_rejected_cleanly_not_panicking() {
        // groups_input = 2 with channels = 3 (3 % 2 != 0): the block-diagonal layout
        // can't be formed. This must surface as a clean `Err`, not a `Conv1d` panic.
        let layers = vec![mk_layer(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 3, "head_size": 1,
            "kernel_size": 1, "dilations": [1], "activation": "Tanh",
            "gated": false, "head_bias": false, "groups_input": 2
        }))];
        let model = wavenet_model(layers);
        assert!(matches!(
            WaveNet::new(&model),
            Err(Error::UnsupportedFeature(f)) if f.contains("divisible by groups")
        ));
    }

    #[test]
    fn wavenet_new_rejects_non_wavenet() {
        let lstm = r#"{
            "version": "0.5.4", "architecture": "LSTM",
            "config": { "input_size": 1, "hidden_size": 4, "num_layers": 1 },
            "weights": [0.0]
        }"#;
        let model = NamModel::from_json_str(lstm).unwrap();
        assert!(matches!(
            WaveNet::new(&model),
            Err(Error::UnsupportedArchitecture(_))
        ));
    }

    /// End-to-end on the realistic standard model: the block `process_buffer` must
    /// equal a per-sample `process_sample` loop over the same signal, including
    /// across `MAX_BLOCK` chunk boundaries. `tests/parity.rs` drives `process_buffer`
    /// (the block path) and pins it to the reference NAM oracle within 1e-5; this
    /// test additionally ties the block path to the per-sample path, so the two are
    /// transitively guaranteed equivalent and both oracle-correct.
    #[test]
    fn process_buffer_equals_process_sample_loop_on_standard_model() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_standard.nam");
        let json = std::fs::read_to_string(path).expect("read standard fixture");
        let model = NamModel::from_json_str(&json).expect("parse standard fixture");

        // A signal longer than MAX_BLOCK so chunking is exercised.
        let len = 2 * MAX_BLOCK + 137;
        let signal: Vec<f32> = (0..len)
            .map(|i| (i as f32 * 0.013).sin() * 0.5 + (i as f32 * 0.27).sin() * 0.2)
            .collect();

        let mut per_sample = WaveNet::new(&model).unwrap();
        let want: Vec<f32> = signal
            .iter()
            .map(|&x| per_sample.process_sample(x))
            .collect();

        let mut block = WaveNet::new(&model).unwrap();
        let mut got = signal.clone();
        block.process_buffer(&mut got);

        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "sample {i}: block {g}, per-sample {w}"
            );
        }
    }

    #[test]
    fn a2_leaky_relu_and_conv_head_parse_and_build() {
        // LeakyReLU + multi-tap conv head (kernel_size=16) are now fully supported.
        // Verify the config parses and builds (weight count determines valid input).
        let json = r#"{
            "version":"0.7.0","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":2,"bottleneck":2,
                    "dilations":[1,2],"kernel_sizes":[3,3],
                    "activation":[{"type":"LeakyReLU"},{"type":"LeakyReLU"}],
                    "head":{"out_channels":1,"kernel_size":16,"bias":true},
                    "layer1x1":{"active":true,"groups":1},
                    "gating_mode":["none","none"]}],
                "head":null,"head_scale":0.5},
            "weights":[]}"#;
        let model0 = NamModel::from_json_str(json).expect("parses cleanly now");
        let cfg = match &model0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        let n = expected_weight_count(cfg).unwrap();
        let model = NamModel {
            version: "0.7.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg.clone()),
            weights: vec![0.0; n],
            sample_rate: None,
            metadata: None,
        };
        assert!(
            WaveNet::new(&model).is_ok(),
            "LeakyReLU + multi-tap conv head should now build"
        );
    }

    #[test]
    fn a1_still_builds_and_runs_after_typed_config() {
        let model = NamModel::from_json_str(TINY).unwrap();
        let mut wn = WaveNet::new(&model).unwrap();
        let mut buf = [0.5_f32];
        wn.process_buffer(&mut buf);
        assert!((buf[0] - 10.0).abs() < 1e-5, "got {}", buf[0]);
    }

    /// Non-power-of-2 and out-of-order dilations with kernel 6 must size buffers
    /// correctly: receptive field is order-independent, and the block path equals the
    /// per-sample path. Mirrors A2's `[1,5,29,97,227]`-style dilations.
    #[test]
    fn non_pow2_out_of_order_dilations_size_correctly() {
        let json = r#"{
            "version":"0.7.0","architecture":"WaveNet","config":{"layers":[{
                "input_size":1,"condition_size":1,"channels":2,"head_size":1,
                "kernel_size":6,"dilations":[97,1,227,5,29],"activation":"ReLU",
                "gated":false,"head_bias":false}],"head":null,"head_scale":0.5},
            "weights":[]}"#;
        // Parse the config, then fill weights to the exact expected count so build succeeds.
        let model0 = NamModel::from_json_str(json).unwrap();
        let cfg = match &model0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        let n = expected_weight_count(cfg).unwrap();
        let weights: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let model = NamModel {
            version: "0.7.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg.clone()),
            weights,
            sample_rate: None,
            metadata: None,
        };

        // rf = 1 + (k-1)*sum(dilations), order-independent.
        let want_rf = 1 + (6 - 1) * (97 + 1 + 227 + 5 + 29);
        let mut per_sample = WaveNet::new(&model).unwrap();
        assert_eq!(per_sample.receptive_field(), want_rf);

        // block path == per-sample path over a signal longer than MAX_BLOCK.
        let len = MAX_BLOCK + 200;
        let signal: Vec<f32> = (0..len).map(|i| (i as f32 * 0.017).sin() * 0.4).collect();
        let want: Vec<f32> = signal
            .iter()
            .map(|&x| per_sample.process_sample(x))
            .collect();
        let mut block = WaveNet::new(&model).unwrap();
        let mut got = signal.clone();
        block.process_buffer(&mut got);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "sample {i}: block {g}, per-sample {w}"
            );
        }
    }

    #[test]
    fn multitap_head_config_now_builds() {
        // Weight count: rechannel 2 + 2 layers*(conv 2*2*3+2=14, mix 2, one 2*2+2=6 =>22)
        // + head(1*2*4=8 + bias 1 =9) + head_scale 1 = 56.
        let json = r#"{
            "version":"0.7.0","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":2,"bottleneck":2,
                    "dilations":[1,2],"kernel_sizes":[3,3],
                    "activation":[{"type":"ReLU"},{"type":"ReLU"}],
                    "head":{"out_channels":1,"kernel_size":4,"bias":true},
                    "layer1x1":{"active":true,"groups":1},
                    "gating_mode":["none","none"]}],
                "head":null,"head_scale":0.5},
            "weights":[]}"#;
        let model0 = NamModel::from_json_str(json).unwrap();
        let cfg = match &model0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        let n = expected_weight_count(cfg).unwrap();
        assert_eq!(n, 56, "expected 56 weights for this conv-head config");
        let weights: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect();
        let model = NamModel {
            version: "0.7.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg.clone()),
            weights,
            sample_rate: None,
            metadata: None,
        };
        let mut wn = WaveNet::new(&model).expect("conv-head model builds");
        let signal: Vec<f32> = (0..256).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let want: Vec<f32> = {
            let mut w = WaveNet::new(&model).unwrap();
            signal.iter().map(|&x| w.process_sample(x)).collect()
        };
        let mut got = signal.clone();
        wn.process_buffer(&mut got);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "sample {i}: block {g} vs per-sample {w}"
            );
        }
    }

    #[test]
    fn formerly_guarded_a2_features_now_build() {
        // grouped input conv + head1x1 + bottleneck<channels + FiLM + BLENDED + non-sigmoid
        // secondary, in one array. Weight count drives the (zeroed) blob length.
        let json = r#"{
            "version":"0.7.0","architecture":"WaveNet","config":{"layers":[{
                "input_size":1,"condition_size":1,"channels":4,"bottleneck":2,
                "dilations":[1,2],"kernel_sizes":[3,3],
                "activation":[{"type":"Tanh"},{"type":"Tanh"}],
                "gating_mode":["blended","blended"],
                "secondary_activation":[{"type":"Tanh"},{"type":"Tanh"}],
                "groups_input":2,"groups_input_mixin":1,
                "layer1x1":{"active":true,"groups":2},
                "head1x1":{"active":true,"out_channels":3,"groups":1},
                "head":{"out_channels":1,"kernel_size":1,"bias":false},
                "conv_post_film":{"active":true,"shift":true,"groups":1},
                "activation_post_film":{"active":true,"shift":false,"groups":1},
                "layer1x1_post_film":{"active":true,"shift":false,"groups":1}
            }],"head":null,"head_scale":0.5},"weights":[]}"#;
        let m0 = NamModel::from_json_str(json).unwrap();
        let cfg = match &m0.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        let n = expected_weight_count(cfg).unwrap();
        let weights: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();
        let model = NamModel {
            version: "0.7.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(cfg.clone()),
            weights,
            sample_rate: None,
            metadata: None,
        };
        assert!(
            WaveNet::new(&model).is_ok(),
            "full A2 feature layer must build now"
        );

        // Inactive-layer1x1 (bottleneck==channels) also builds.
        let json2 = r#"{"version":"0.7.0","architecture":"WaveNet","config":{"layers":[{
            "input_size":1,"condition_size":1,"channels":2,"bottleneck":2,
            "dilations":[1],"kernel_sizes":[3],"activation":[{"type":"ReLU"}],
            "gating_mode":["none"],"layer1x1":{"active":false,"groups":1},
            "head":{"out_channels":1,"kernel_size":1,"bias":false}}],
            "head":null,"head_scale":0.5},"weights":[]}"#;
        let m2 = NamModel::from_json_str(json2).unwrap();
        let c2 = match &m2.config {
            crate::model::ModelConfig::WaveNet(c) => c,
            _ => unreachable!(),
        };
        let n2 = expected_weight_count(c2).unwrap();
        let model2 = NamModel {
            version: "0.7.0".into(),
            architecture: "WaveNet".into(),
            config: crate::model::ModelConfig::WaveNet(c2.clone()),
            weights: vec![0.0; n2],
            sample_rate: None,
            metadata: None,
        };
        assert!(
            WaveNet::new(&model2).is_ok(),
            "inactive layer1x1 must build now"
        );
    }

    // ---- Size ceilings: `MAX_RECEPTIVE_FIELD` and `MAX_HISTORY_FLOATS` ----
    //
    // The crafted files of issue #72 (dilations of 2^40 and up) are in
    // `tests/crafted_files.rs`. These pin where the ceilings sit.

    fn parse(file: serde_json::Value) -> NamModel {
        NamModel::from_json_str(&file.to_string()).unwrap()
    }

    fn wavenet_cfg(model: &NamModel) -> &WaveNetConfig {
        match &model.config {
            ModelConfig::WaveNet(cfg) => cfg,
            _ => unreachable!(),
        }
    }

    /// A complete one-layer, one-channel WaveNet file whose conv has two taps,
    /// `dilation` apart. Its receptive field is `1 + dilation`, and its history is one
    /// row of `2 * dilation` columns (given `dilation >= MAX_BLOCK`). Nine weights:
    /// rechannel 1, conv 2 + 1, mixin 1, 1x1 1 + 1, head 1, head_scale 1.
    fn two_taps(dilation: usize) -> serde_json::Value {
        serde_json::json!({
            "version": "0.5.4", "architecture": "WaveNet",
            "config": {
                "layers": [{
                    "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
                    "kernel_size": 2, "dilations": [dilation], "activation": "ReLU",
                    "gated": false, "head_bias": false
                }],
                "head": null, "head_scale": 1.0
            },
            "weights": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        })
    }

    #[test]
    fn receptive_field_ceiling_is_inclusive() {
        let at = parse(two_taps(MAX_RECEPTIVE_FIELD - 1));
        let wn = WaveNet::new(&at).expect("a receptive field at the ceiling builds");
        assert_eq!(wn.receptive_field(), MAX_RECEPTIVE_FIELD);
        assert_eq!(wn.prewarm_samples(), MAX_RECEPTIVE_FIELD);

        let past = parse(two_taps(MAX_RECEPTIVE_FIELD));
        assert!(matches!(WaveNet::new(&past), Err(Error::ConfigTooLarge)));
    }

    /// `head_dilation` is as free of the weight count as a layer's dilation is, and
    /// both size checks count it: a head of two taps `head_dilation` apart has a
    /// receptive field of `1 + head_dilation` and one row of `2 * head_dilation`
    /// columns of history (given `head_dilation >= MAX_BLOCK`), exactly as
    /// [`two_taps`] has for a layer.
    #[test]
    fn the_size_ceilings_count_a_dilated_head() {
        // Nine weights: rechannel 1, conv 1 + 1, mixin 1, 1x1 1 + 1, head 2, head_scale 1.
        let dilated_head = |head_dilation: usize| {
            parse(serde_json::json!({
                "version": "0.7.0", "architecture": "WaveNet",
                "config": {
                    "layers": [{
                        "input_size": 1, "condition_size": 1, "channels": 1,
                        "kernel_size": 1, "dilations": [1], "activation": "ReLU",
                        "head": {
                            "out_channels": 1, "kernel_size": 2,
                            "head_dilation": head_dilation, "bias": false
                        }
                    }],
                    "head": null, "head_scale": 1.0
                },
                "weights": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            }))
        };

        let at = dilated_head(MAX_RECEPTIVE_FIELD - 1);
        assert_eq!(history_floats(&at).unwrap(), 2 * (MAX_RECEPTIVE_FIELD - 1));
        let wn = WaveNet::new(&at).expect("a receptive field at the ceiling builds");
        assert_eq!(wn.receptive_field(), MAX_RECEPTIVE_FIELD);
        assert_eq!(wn.prewarm_samples(), MAX_RECEPTIVE_FIELD);

        let past = dilated_head(MAX_RECEPTIVE_FIELD);
        assert!(matches!(WaveNet::new(&past), Err(Error::ConfigTooLarge)));
    }

    /// The worst case the ceiling lets through still loads the ordinary way: the
    /// history is allocated, the prewarm runs over all of it, and the model works.
    #[test]
    fn a_model_at_the_receptive_field_ceiling_loads_prewarmed() {
        let at = parse(two_taps(MAX_RECEPTIVE_FIELD - 1));
        let mut model = crate::Model::from_nam(&at).expect("loads");
        assert_eq!(model.prewarm_samples(), MAX_RECEPTIVE_FIELD);
        let mut buf = [0.5_f32; 64];
        model.process_buffer(&mut buf);
        assert!(buf.iter().all(|y| y.is_finite()));
    }

    #[test]
    fn receptive_field_ceiling_counts_the_condition_dsp() {
        // The nested model alone is well inside the ceiling, and so is the outer one.
        // The outer model's receptive field starts from the nested one's, and it is
        // that sum the ceiling is held to.
        let half = MAX_RECEPTIVE_FIELD / 2;
        let with_nested = |dilation: usize| {
            let mut outer = two_taps(dilation);
            outer["config"]["condition_dsp"] = two_taps(half); // rf = half + 1
            parse(outer)
        };

        let wn = WaveNet::new(&with_nested(half - 1)).expect("the sum is at the ceiling");
        assert_eq!(wn.receptive_field(), MAX_RECEPTIVE_FIELD);

        assert!(matches!(
            WaveNet::new(&with_nested(half)),
            Err(Error::ConfigTooLarge)
        ));
    }

    #[test]
    fn the_ceiling_is_on_the_prewarm_length_so_an_lstm_condition_dsp_counts() {
        // An LSTM has no receptive field, but it prewarms for half a second: 24,000
        // samples at 48 kHz. The outer WaveNet's prewarm starts from there.
        let with_lstm = |dilation: usize| {
            let mut outer = two_taps(dilation);
            // The two state the same rate, or the file is refused for that.
            outer["sample_rate"] = serde_json::json!(48000);
            outer["config"]["condition_dsp"] = serde_json::json!({
                "version": "0.5.4", "architecture": "LSTM", "sample_rate": 48000,
                "config": {"input_size": 1, "hidden_size": 1, "num_layers": 1},
                "weights": vec![0.0; 16]
            });
            parse(outer)
        };
        let fits = MAX_RECEPTIVE_FIELD - 24_000;

        let wn = WaveNet::new(&with_lstm(fits)).expect("the prewarm is at the ceiling");
        assert_eq!(wn.prewarm_samples(), MAX_RECEPTIVE_FIELD);
        assert_eq!(wn.receptive_field(), fits);

        // One more sample of reach is refused, with the receptive field still 24,000
        // short of the ceiling. The same WaveNet without the LSTM loads.
        assert!(matches!(
            WaveNet::new(&with_lstm(fits + 1)),
            Err(Error::ConfigTooLarge)
        ));
        assert!(WaveNet::new(&parse(two_taps(fits + 1))).is_ok());
    }

    /// What `ConfigTooLarge` promises is that the model that is too large is never
    /// built, not that nothing is. A model that is too large on its own allocates
    /// nothing. One that is too large only together with what comes before it (the
    /// `condition_dsp` it starts from, or an earlier submodel of its container) is
    /// found out after that part was built, and that part is within the ceilings.
    #[test]
    fn the_model_that_is_too_large_is_never_built() {
        let half = MAX_RECEPTIVE_FIELD / 2;
        // The convs are built on this thread, so the count is this load's alone.
        let history_allocated_before_refusing = |model: &NamModel| {
            conv::HISTORY_ALLOCATED.with(|total| total.set(0));
            assert!(matches!(
                crate::Model::from_nam(model),
                Err(Error::ConfigTooLarge)
            ));
            conv::HISTORY_ALLOCATED.with(|total| total.get())
        };
        // `two_taps(half)` keeps one row of `2 * half` columns.
        let one_model = 2 * half;
        assert!(one_model <= MAX_HISTORY_FLOATS);

        let alone = parse(two_taps(MAX_RECEPTIVE_FIELD));
        assert_eq!(history_allocated_before_refusing(&alone), 0);

        // Inside the ceiling apart, past it together: the nested model is built, the
        // outer one is not.
        let mut chained = two_taps(half);
        chained["config"]["condition_dsp"] = two_taps(half);
        assert_eq!(
            history_allocated_before_refusing(&parse(chained)),
            one_model
        );

        // A container whose second submodel is too large: the first is built.
        let container = serde_json::json!({
            "version": "0.7.0", "architecture": "SlimmableContainer",
            "config": {"submodels": [
                {"max_value": 0.5, "model": two_taps(half)},
                {"max_value": 1.0, "model": two_taps(MAX_RECEPTIVE_FIELD)}
            ]},
            "weights": []
        });
        assert_eq!(
            history_allocated_before_refusing(&parse(container)),
            one_model
        );

        // The history budget is different: it is one sum over the whole file, taken
        // before any of it is built. Each submodel here is fine on its own.
        let longest = MAX_RECEPTIVE_FIELD - 1; // one row of `2 * longest` columns
        let too_many = MAX_HISTORY_FLOATS / (2 * longest) + 1;
        let submodels: Vec<_> = (0..too_many)
            .map(|i| serde_json::json!({"max_value": 1.0 + i as f64, "model": two_taps(longest)}))
            .collect();
        let over_budget = serde_json::json!({
            "version": "0.7.0", "architecture": "SlimmableContainer",
            "config": {"submodels": submodels},
            "weights": []
        });
        assert_eq!(history_allocated_before_refusing(&parse(over_budget)), 0);
    }

    /// NAM Core runs `wavenet_a2_feature_test.nam`. This crate refuses it, because its
    /// nested `condition_dsp` mixes gating modes within an array, and that is found
    /// before the nested model's wiring is looked at. The wiring and width checks
    /// must not be a second reason to refuse it: they may only turn away what NAM
    /// Core cannot run either. So run them here, on both models, by hand.
    #[test]
    fn the_wiring_checks_pass_the_namcore_feature_test_model() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/wavenet_a2_feature_test.nam");
        let json = std::fs::read_to_string(path).expect("read fixture");
        let outer = NamModel::from_json_str(&json).expect("parse fixture");
        let nested = wavenet_cfg(&outer)
            .condition_dsp
            .as_deref()
            .expect("it has a condition_dsp");
        assert!(matches!(
            check_unsupported_features(wavenet_cfg(nested)),
            Err(Error::UnsupportedFeature(why)) if why.contains("gating")
        ));

        for model in [&outer, nested] {
            let cfg = wavenet_cfg(model);
            check_wiring(cfg).expect("the arrays are wired up");
            check_history_budget(model).expect("no conv is without channels");
            receptive_field(cfg, 1).expect("the receptive field is small");
        }
        // The conditioning widths: the nested model has no `condition_dsp` of its
        // own, and the outer one is conditioned on the nested model's 8 head rows.
        let widths = |model: &NamModel| -> Vec<usize> {
            let layers = &wavenet_cfg(model).layers;
            layers.iter().map(|la| la.condition_size).collect()
        };
        assert!(widths(nested).iter().all(|&c| c == 1));
        let nested_out = wavenet_cfg(nested).layers.last().unwrap().head_size;
        assert_eq!(nested_out, 8);
        assert!(widths(&outer).iter().all(|&c| c == nested_out));
    }

    #[test]
    fn history_floats_counts_every_conv_that_keeps_history() {
        // One array of 3 channels with a 5-tap, 2-channel head, then a post-stack
        // head of two convs. A history shorter than a block gets a block of headroom
        // (`hist_len + 1024` columns); a longer one gets its own length again.
        let file = serde_json::json!({
            "version": "0.7.0", "architecture": "WaveNet",
            "config": {
                "layers": [{
                    "input_size": 1, "condition_size": 1, "channels": 3,
                    "kernel_size": 3, "dilations": [1, 600], "activation": "ReLU",
                    "head": {"out_channels": 2, "kernel_size": 5, "bias": false}
                }],
                "head": {
                    "channels": 4, "out_channels": 1,
                    "kernel_sizes": [16, 3], "activation": "ReLU"
                },
                "head_scale": 1.0
            },
            "weights": []
        });
        let layers = 3 * (2 + 1024) + 3 * (1200 + 1200); // 3 channels in, each
        let array_head = 3 * (4 + 1024); // reads the 3-wide head accumulator
        let post_stack = 2 * (15 + 1024) + 4 * (2 + 1024); // 2 in, then 4 in
        let one = layers + array_head + post_stack;
        let model = parse(file.clone());
        assert_eq!(history_floats(&model).unwrap(), one);
        // The same convs, one row each, are the receptive field.
        assert_eq!(
            receptive_field(wavenet_cfg(&model), 1).unwrap(),
            1 + 2 + 1200 + 4 + 15 + 2
        );

        // A nested condition_dsp is counted with the model that owns it.
        let mut outer = file.clone();
        outer["config"]["condition_dsp"] = file.clone();
        assert_eq!(history_floats(&parse(outer)).unwrap(), 2 * one);

        // Every submodel of a container is built, so every one is counted. An LSTM
        // keeps no convolution history.
        let lstm = serde_json::json!({
            "version": "0.5.4", "architecture": "LSTM",
            "config": {"input_size": 1, "hidden_size": 1, "num_layers": 1},
            "weights": []
        });
        let container = serde_json::json!({
            "version": "0.7.0", "architecture": "SlimmableContainer",
            "config": {"submodels": [
                {"max_value": 0.25, "model": lstm},
                {"max_value": 0.5, "model": file.clone()},
                {"max_value": 0.75, "model": file.clone()},
                {"max_value": 1.0, "model": file}
            ]},
            "weights": []
        });
        assert_eq!(history_floats(&parse(container)).unwrap(), 3 * one);
    }

    /// The check is only worth anything if it counts what is really allocated. So:
    /// for every committed fixture, the history the check predicts from the config
    /// is the history the convs then allocate, to the value. A conv that keeps
    /// history but is missing from `history_convs` fails this as soon as a fixture
    /// uses it.
    #[test]
    fn history_floats_is_what_building_allocates() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let mut checked = 0;
        for entry in std::fs::read_dir(dir).expect("read tests/fixtures") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("nam") {
                continue;
            }
            let json = std::fs::read_to_string(&path).expect("read fixture");
            let model = NamModel::from_json_str(&json).expect("parse fixture");
            let predicted = history_floats(&model).expect("no fixture overflows");

            // The convs are built on this thread, so the count is this model's alone.
            conv::HISTORY_ALLOCATED.with(|total| total.set(0));
            if crate::Model::from_nam(&model).is_err() {
                continue; // `wavenet_a2_feature_test.nam` is rejected, by design.
            }
            let allocated = conv::HISTORY_ALLOCATED.with(|total| total.get());
            assert_eq!(predicted, allocated, "{}", path.display());
            checked += 1;
        }
        assert!(checked >= 20, "only {checked} fixtures checked");
    }

    #[test]
    fn history_budget_bounds_width_as_well_as_reach() {
        // 64 channels of a two-tap conv keep `64 * 2 * dilation` values. The receptive
        // field, `1 + dilation`, stays at half its ceiling: only the width is large.
        let wide = |dilation: usize| {
            wavenet_model(vec![mk_layer(serde_json::json!({
                "input_size": 1, "condition_size": 1, "channels": 64, "head_size": 1,
                "kernel_size": 2, "dilations": [dilation], "activation": "ReLU",
                "gated": false, "head_bias": false
            }))])
        };
        let fits = MAX_HISTORY_FLOATS / (64 * 2);

        // Not built: it would be the whole 256 MiB.
        assert_eq!(history_floats(&wide(fits)).unwrap(), MAX_HISTORY_FLOATS);
        assert!(check_history_budget(&wide(fits)).is_ok());

        let over = wide(fits + 1);
        assert!(receptive_field(wavenet_cfg(&over), 1).is_ok());
        assert!(matches!(WaveNet::new(&over), Err(Error::ConfigTooLarge)));
    }

    #[test]
    fn a_container_shares_one_history_budget() {
        // Submodels with the longest receptive field a model may have, one channel
        // each. Any one of them is far inside the budget; enough of them are not.
        let longest = MAX_RECEPTIVE_FIELD - 1;
        let container = |n: usize| {
            let submodels: Vec<_> = (0..n)
                .map(|i| serde_json::json!({"max_value": 1.0 + i as f64, "model": two_taps(longest)}))
                .collect();
            parse(serde_json::json!({
                "version": "0.7.0", "architecture": "SlimmableContainer",
                "config": {"submodels": submodels},
                "weights": []
            }))
        };
        let fit = MAX_HISTORY_FLOATS / (2 * longest);
        assert!(fit > 1);

        // Not built: it would allocate the whole budget and prewarm every submodel.
        assert!(check_history_budget(&container(fit)).is_ok());

        assert!(matches!(
            crate::Model::from_nam(&container(fit + 1)),
            Err(Error::ConfigTooLarge)
        ));
    }
}
