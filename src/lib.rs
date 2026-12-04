#![deny(missing_docs)]
//! # nam-rs
//!
//! Pure-Rust, real-time-safe inference for [Neural Amp Modeler] (NAM) `.nam` models.
//!
//! This crate loads a `.nam` file and runs its neural-network forward pass — a whole
//! buffer at a time (WaveNet uses a cache-friendly block kernel), or one sample at a
//! time — with no heap allocation on the audio thread. It is a from-scratch Rust port
//! of NAM's inference, written against the reference implementations under
//! [Attribution](#attribution) and validated numerically against them.
//!
//! ## Quickstart
//!
//! ```no_run
//! use nam_rs::{Model, NamModel};
//!
//! // Off the audio thread: parsing, construction and buffers all allocate here.
//! // The model comes back settled against silence, so the first real block is
//! // clean; `model.reset()` returns it to this state.
//! let file = NamModel::from_file("twin_reverb.nam")?;
//! let mut model = Model::from_nam(&file)?;
//! let mut block = vec![0.0_f32; 512];
//!
//! // On the audio thread, once per block: in place, no allocation. State carries
//! // across calls, so block-wise output matches one whole-buffer call.
//! model.process_buffer(&mut block);
//! # Ok::<(), nam_rs::Error>(())
//! ```
//!
//! ## Design contract
//!
//! 1. **Parity.** The forward pass matches the canonical Python and C++
//!    implementations for the same `.nam` file and input, from the first sample: a
//!    [`Model`] starts settled, as the references do. "Matches" is two bounds on the
//!    difference from the reference: an error-to-signal ratio (error energy over
//!    reference energy) of at most `1e-10`, and no sample off by more than `1e-4`,
//!    times the reference's peak where that is above 1. Real models sit far inside
//!    both: over 109 captures the worst error-to-signal ratio is `2.5e-12` and the
//!    worst sample is `1.3e-5` off. Enforced by `tests/parity.rs` and
//!    `tests/prewarm.rs` against reference-generated fixtures.
//!
//!    For a Sequential "the reference" needs saying more exactly. It is the settled
//!    chain: the Python trainer's forward pass, and NAM Core reset with a buffer at
//!    least as long as the chain's [`Model::prewarm_samples`]. A NAM Core host with a
//!    shorter buffer, the NAM plugin among them, does not start a chain settled, and
//!    differs from this crate for about the chain's receptive field after a load or
//!    a reset. [Prewarm and state](#prewarm-and-state) has the size of it.
//! 2. **Real-time safety.** [`Model::process_buffer`] performs no heap allocation, no
//!    locking and no system calls, on every architecture. All scratch buffers are
//!    allocated in [`Model::from_nam`]. Enforced by `tests/rt_safety.rs`.
//!
//! ## Architectures
//!
//! [`Model`] dispatches on the architecture the file declares, so you never branch on
//! it yourself:
//!
//! - **WaveNet** — a dilated-convolution stack.
//! - **LSTM** — recurrent, evaluated one sample at a time.
//! - **Linear** — an impulse response, convolved directly with the input.
//! - **SlimmableContainer** — a multiplexer over complete standalone submodels, each
//!   itself a full model.
//! - **Sequential** — complete models run in series, each on the output of the one
//!   before it: an amp model followed by an impulse response, for instance.
//!
//! NAM Core's remaining architecture, ConvNet, is not implemented: a file that
//! declares it fails at load with [`Error::UnsupportedArchitecture`].
//!
//! A Linear model runs with one input and one output channel, at the file's own
//! sample rate. NAM Core goes further in four ways that this crate does not: it
//! runs multi-channel shapes (refused here with [`Error::UnsupportedFeature`]), it
//! resamples the response when run at another rate, it switches to an FFT
//! convolution for long responses, and it can load a response from a `.wav`.
//! [`Linear`] has the details, and the order the file stores the taps in. A Linear
//! can also be a container's submodel, a WaveNet's `condition_dsp` or a child of a
//! Sequential.
//!
//! A `Sequential` holds its children as complete models, of any architecture here,
//! another Sequential included, and it can itself be a container's submodel. It
//! follows NAM Core's load rules: at least one child, no weights of its own, and
//! every stated sample rate the same. Three things NAM Core does are not here. The
//! chain is mono, as every model in this crate is. A Sequential is refused as a
//! WaveNet's `condition_dsp`, with [`Error::UnsupportedFeature`]. And a container
//! among its children runs its full submodel with no dial to turn, which is NAM
//! Core's behaviour too. [`Sequential`] has the details, how a chain is settled, and
//! which NAM Core output a chain is held to.
//!
//! A `SlimmableContainer` carries a width dial as a CPU/quality trade-off. Each
//! submodel keeps its own state, so switching mid-stream leaves the newly-selected
//! submodel to carry on from wherever it last left off. [`Model::from_nam`] and
//! [`Model::reset`] settle every submodel, so the first switch to each one lands on a
//! settled model.
//! NAM Core instead resets a submodel as it switches to it.
//! [`Slimmable::select_and_reset`] and [`Slimmable::set_slim_size_and_reset`] opt in
//! to that: the incoming submodel starts from its settled state on every switch, not
//! only the first.
//! Switching allocates nothing and takes no locks either way, so it is safe to call
//! from the audio thread.
//!
//! ```no_run
//! # use nam_rs::{Model, NamModel};
//! # let file = NamModel::from_file("slimmable.nam")?;
//! let mut model = Model::from_nam(&file)?;
//!
//! if let Some(slim) = model.as_slimmable_mut() {
//!     // Activates the first submodel whose `max_value` exceeds 0.5 — the
//!     // smallest one that covers the requested width, not the largest below it.
//!     slim.set_slim_size(0.5);
//!     assert!(slim.active_index() < slim.len());
//!
//!     // Or address a submodel by index; out of range clamps to the last one.
//!     slim.select(0);
//!
//!     // The same, but the submodel is reset before it takes over, as NAM Core
//!     // does, instead of resuming from the state it was last left in.
//!     slim.select_and_reset(1);
//!     slim.set_slim_size_and_reset(0.5);
//!
//!     // The dial values where the active submodel changes, for snapping a control
//!     // to the submodel boundaries: one fewer than there are submodels.
//!     assert_eq!(slim.size_breakpoints().len(), slim.len() - 1);
//! }
//! # Ok::<(), nam_rs::Error>(())
//! ```
//!
//! ## A2 feature support
//!
//! "A2" is NAM's second-generation architecture family. An A2 file may be a single
//! WaveNet using the newer feature set, or a `SlimmableContainer` holding several
//! submodels; the file declares which.
//!
//! Supported:
//!
//! - FiLM conditioning
//! - Gating, GATED and BLENDED. A gate's activation is the file's
//!   `secondary_activation`, read where NAM Core reads it: for a layer that
//!   `gating_mode` gates. For a layer with no gate the key is not read, and a file
//!   that uses the older `gated` key gates with a Sigmoid whatever the key holds
//! - Bottleneck and grouped convolutions
//! - Per-array heads, including multi-tap conv heads and dilated ones
//!   (`head_dilation`)
//! - The optional post-stack head
//! - `condition_dsp` — a nested model whose output replaces the conditioning fed to
//!   every array, multi-channel output included
//! - Nine of NAM Core's eleven activations: Tanh, ReLU, Sigmoid, LeakyReLU, Hardtanh,
//!   Softsign, SiLU, Hardswish and Fasttanh, each as a layer's activation, as a
//!   gate's, and in the post-stack head. Fasttanh is NAM Core's rational
//!   approximation of `tanh` as an activation a file names. It is not NAM Core's
//!   `enable_fast_tanh` switch, which runs that curve in place of Tanh and which this
//!   crate does not have: Tanh here always means `tanh`
//!
//! Rejected at load, with [`Error::UnsupportedFeature`] or
//! [`Error::UnsupportedActivation`]:
//!
//! - Multi-channel input (`in_channels != 1`)
//! - A post-stack head with `out_channels != 1`
//! - Mixed gating modes within one layer array
//! - NAM Core's other two activations, LeakyHardtanh and PReLU, and any name
//!   outside its eleven
//!
//! Structurally inconsistent files are rejected at load too, rather than surfacing
//! later: a conditioning width that disagrees with the `condition_dsp` output (or,
//! with no `condition_dsp`, with the mono input), a layer array whose `input_size` is
//! not the channel count of the array before it, a convolution or LSTM with no
//! channels, grouped convolutions whose channel counts are not divisible by the group
//! count, a layer with no `layer1x1` whose bottleneck is not as wide as its channels,
//! a container with no submodels, one whose `max_value`s do not ascend to at least
//! 1.0, one with a submodel at another sample rate, a WaveNet whose `condition_dsp`
//! is at another sample rate (see "Sample rate" below), a Sequential with no
//! children, with weights of its own, or with children at different sample rates,
//! and similar. Most of these NAM
//! Core refuses too, or runs only through undefined behaviour. Three it does run are
//! refused here all the same, because a zero width leaves a size in the file that
//! nothing bounds, and their output is silence or a constant: an LSTM with
//! `hidden_size` 0, an active `head1x1` with no output channels, and a post-stack head
//! of two or more convolutions with no hidden channels. A fourth is a Linear with a
//! `receptive_field` of 0, whose output is only its bias. A dilation of 0 is refused
//! as well, in a layer's `dilations` or as a head's `head_dilation`: NAM Core runs it,
//! with every tap of that convolution reading the current sample.
//!
//! So is a file that describes a model far larger than any real one. A WaveNet whose
//! dilations add up to an enormous receptive field, for instance, fails with
//! [`Error::ConfigTooLarge`] and is never built, where it would otherwise exhaust
//! memory or spend minutes prewarming. So does a Sequential whose children would
//! take as long between them. The ceilings are listed on that error. (A
//! Linear's response has none of its own. Every tap of it is a weight in the file,
//! so a `receptive_field` the weights do not back is an
//! [`Error::WeightCountMismatch`], found before anything is allocated.)
//!
//! ## File versions
//!
//! A `.nam` file declares the version of the format it is written in, and the loaders
//! accept the versions NAM Core loads: `0.5.0` up to any `0.7.x`. Every other fails
//! with [`Error::UnsupportedVersion`], which carries the version: an older file, a
//! newer minor or major version, or a `version` string that is not three
//! dot-separated numbers. (A `version` that is not a string at all is not a `.nam`
//! document, and fails with [`Error::Json`].) The check comes before the file's
//! `config` is read, so a file that is too old or too new says so, where it would
//! otherwise fail on whichever field its format lacks.
//!
//! `0.7.0` is the latest version NAM Core supports in full. It treats a later `0.7.x`
//! as partially supported: it prints a warning and loads the file anyway. Such a file
//! loads here too, and without a warning, because a library has nowhere to print one.
//! It may hold fields this crate does not read, so compare [`NamModel::version`]
//! yourself if you want to tell the user.
//!
//! A nested model, a `condition_dsp`, a container's submodel or a Sequential's child,
//! declares a version of its own. Each is held to the same range, as in NAM Core, and
//! each can be a later
//! `0.7.x` when the file's own version is not, so a host that warns should look at
//! the nested versions too.
//!
//! ## Prewarm and state
//!
//! [`Model::from_nam`] returns a **prewarmed** model: one that has been settled
//! against silence, so its first output samples are already what the model produces
//! once it has been running. [`Model::reset`] returns it to exactly that state. NAM
//! Core prewarms in its `Reset()` too, by pushing silence onto whatever state the
//! model is in, which for a model that settles within that silence comes to the same
//! thing. A model built here matches NAM Core from its first sample.
//!
//! Why it matters: a network that starts from zero-filled history is not at rest.
//! Its biases mean that silence does not leave the state at zero, so the opening
//! samples of an un-prewarmed model are an audible startup transient:
//! [`Model::receptive_field`] samples of it for a WaveNet, and up to about half a
//! second for an LSTM whose stored initial state is not already settled. Prewarming
//! runs [`Model::prewarm_samples`] samples of silence through the model first (the
//! receptive field for a WaveNet, half a second of audio for an LSTM). A Linear is the
//! exception: silence leaves its zero-filled history as it is, so it starts settled
//! and its prewarm length is `0`, as in NAM Core.
//!
//! There is one case where the starting state is not NAM Core's: an LSTM whose file
//! states no `sample_rate` and whose stored initial state is not already settled. NAM
//! Core pushes a single buffer of silence through such a model, of whatever size the
//! host resets it with, so the state it starts from depends on the host. `nam-rs`
//! settles the model for the half second it gives a 48 kHz file, which is the state
//! NAM Core reaches when that buffer is long enough. The NAM plugin resets its
//! models with a buffer of 2048 samples at the host's rate.
//! [`Lstm::prewarm_samples`] has the detail.
//!
//! That pass happens once, inside `from_nam`, off the audio thread. The settled state
//! is kept, so `reset` copies it back instead of running the model again: it
//! allocates nothing and is cheap enough for the audio thread. For a
//! `SlimmableContainer` both settle every submodel and leave the active selection
//! where it is.
//!
//! A `Sequential` is settled as a chain: the silence goes through its children in
//! series, because a child rests against the output of the one before it, and a
//! settled model with biases does not put out silence. Its
//! [`Model::prewarm_samples`] is what that takes: what the children need for their
//! own state, added up, plus the chain's receptive field, for each child's history
//! to fill with the resting output of the one before it.
//!
//! NAM Core runs a chain for the first part only, rounded up to a whole buffer of the
//! size the host reset it with, so whether its chain starts settled depends on the
//! host. The reference a chain is held to here is the settled one: NAM Core reset
//! with a buffer long enough to settle the chain (one of `prewarm_samples()` always
//! is), which is also what the Python trainer's forward pass gives, since it pads
//! the chain as a whole by its receptive field. A host with a shorter buffer starts
//! with part of the first child's startup transient still in the later children's
//! histories. The NAM plugin is one: it resets a model with 2048 samples. For NAM's
//! standard WaveNet followed by a 6000-tap impulse response, NAM Core reset that way
//! is up to `4.4e-3` away from the settled chain, against a peak of `0.22`, and more
//! than `1e-4` away for most of the first 3400 samples, about 70 ms. To start where
//! such a host does, build with
//! [`Model::from_nam_without_prewarm`] and push silence for NAM Core's own count,
//! `prewarm_samples() - receptive_field()`, rounded up to a whole number of the
//! host's buffers. [`Sequential`] has the details.
//!
//! **Opting out.** [`Model::from_nam_without_prewarm`] and
//! [`Model::reset_without_prewarm`] give the zero-filled starting state instead. That
//! is what `from_nam` and `reset` did up to and including 0.4.1, so use them if you
//! need output identical to that release, or to compare against a reference that
//! starts from zero history. [`Model::prewarm`] settles such a model on demand; on a
//! model that is already settled it changes nothing, so a host that pre-rolls silence
//! itself keeps working as before.
//!
//! The lower-level [`WaveNet::new`] and [`Lstm::new`] are raw constructors and do not
//! prewarm, as in NAM Core, where the factory settles a model and the constructors do
//! not. Their own `prewarm()` settles them, and their `reset()` returns to the raw
//! starting state. [`Linear::new`] is a raw constructor too, with nothing to prewarm:
//! it returns the same model `from_nam` does. A [`Sequential`] has no constructor of
//! its own: `from_nam` is the way to build one.
//!
//! ## Sample rate
//!
//! A `.nam` is captured at a specific rate ([`Model::expected_sample_rate`], 48 kHz
//! when the file does not say). `nam-rs` does *not* resample — feed the model audio at
//! that rate, or resample in your host first. A mismatched rate produces silently
//! wrong output, because the model's dilations and recurrence are defined in samples,
//! not in seconds. A Linear is no exception: NAM Core resamples an impulse response
//! to the rate it is run at, and `nam-rs` runs the taps as the file stores them.
//!
//! A nested model has a `sample_rate` of its own, and it runs on the same audio as
//! the model around it. A file whose models disagree is refused at load with
//! [`Error::UnsupportedFeature`], by NAM Core's three rules. A container and a submodel
//! may not state different rates, and either may state none. A WaveNet and its
//! `condition_dsp` must state the same rate, or neither may state one: there a rate
//! stated on one side only is a mismatch too, and the 48 kHz default does not stand
//! in for the missing one. A Sequential and its children may not state different
//! rates, any two of them, and any of them may state none. In all three rules a
//! `sample_rate` of `null` counts as none stated, where NAM Core refuses any file
//! that has one; so does `-1`, NAM Core's own value for a rate it does not know.
//!
//! A Sequential that states no rate is the one model whose rate is not what its own
//! file says: it takes the rate of the first child that has one, as in NAM Core.
//! That is what [`Model::expected_sample_rate`] reports for it (48 kHz only when no
//! child has one either), and what the model around it, a container or another
//! Sequential, compares against.
//!
//! ## Processing boundary
//!
//! `nam-rs` runs the model's forward pass and nothing else. The reference NAM plugin
//! additionally applies a DC blocker (high-pass) and, optionally, loudness
//! normalization on the output; those belong to your audio graph rather than to the
//! model. [`Model::loudness`], [`Model::input_level_dbu`] and
//! [`Model::output_level_dbu`] give you the calibration numbers to do that
//! gain-staging yourself.
//!
//! ## Metadata
//!
//! [`NamModel::metadata_typed`] parses the file's `metadata` block into a [`Metadata`]
//! struct — name, who captured it, gear make/model/type, tone type, trainer, export
//! date, loudness and calibration levels. It is descriptive only: everything a model
//! browser shows, and nothing the forward pass uses. Every field is optional and
//! parsed leniently, so one malformed entry never costs you the others, and the
//! unparsed block remains on [`NamModel::metadata`].
//!
//! One derived helper, [`Metadata::includes_cab`], answers the question that changes a
//! signal chain: whether the capture already contains a speaker cabinet, and so
//! whether an impulse response after it would be a second one.
//!
//! ## Loading without a file
//!
//! [`NamModel::from_file`] is one of four loaders. Two parse a model you already hold
//! in memory — one just downloaded, an archive entry, or one embedded in your
//! binary — with no filesystem access:
//!
//! - [`NamModel::from_slice`] takes raw bytes (`&[u8]`), with no detour through a
//!   `String`.
//! - [`NamModel::from_json_str`] takes text (`&str`).
//!
//! The fourth, [`NamModel::from_reader`], reads a model from any [`std::io::Read`]:
//! a socket, a pipe, an open file. It is a convenience that buffers the whole input
//! first; prefer `from_slice` when you can read the bytes yourself.
//!
//! All four share one parser, so they accept the same documents and report a bad one
//! the same way: [`Error::UnsupportedVersion`] for a [file version](#file-versions)
//! outside the supported range, [`Error::UnsupportedArchitecture`] when the file's
//! own architecture is one this crate does not run, and [`Error::Json`] for anything
//! else that is not a `.nam` document this crate reads, a nested model of such an
//! architecture included. The one difference is input that is not UTF-8:
//! `from_file` reads text, so it fails with [`Error::Io`], where the byte loaders
//! report [`Error::Json`].
//!
//! ```
//! use nam_rs::{NamModel, Model};
//!
//! // A minimal single-layer WaveNet, inline for illustration.
//! let json = r#"{
//!     "version": "0.5.4", "architecture": "WaveNet",
//!     "config": {
//!         "layers": [{
//!             "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
//!             "kernel_size": 1, "dilations": [1], "activation": "ReLU",
//!             "gated": false, "head_bias": false
//!         }],
//!         "head": null, "head_scale": 1.0
//!     },
//!     "weights": [1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
//! }"#;
//!
//! let file = NamModel::from_json_str(json)?;
//! let mut model = Model::from_nam(&file)?;
//!
//! let mut buffer = [0.1_f32, 0.2, 0.3, 0.4];
//! model.process_buffer(&mut buffer);
//! # Ok::<(), nam_rs::Error>(())
//! ```
//!
//! ## Performance
//!
//! Prefer [`Model::process_buffer`] to [`Model::process_sample`]. For a WaveNet the
//! block path is many times faster; the [README] has measured figures. For an LSTM the
//! block path runs its AVX2 build on x86-64; on aarch64, and under `x86-fma` on an FMA
//! CPU, both paths run the same code.
//!
//! A Linear is convolved directly, in both paths: one multiply and one add per tap
//! for every sample, vectorized, so the cost grows with the length of the response.
//! That suits the responses a `.nam` usually carries, a cabinet for instance. A very
//! long one, a reverb of several seconds, is where NAM Core's FFT convolution is
//! faster and this crate has no counterpart.
//!
//! The block conv keeps one linear history row per input channel and computes four
//! output channels by eight time steps at a time in registers, sixteen with AVX2 or on
//! aarch64, so every tap is read straight out of the history. On an x86-64 CPU with
//! AVX2 the conv tiles, the activations, the gating and the LSTM's block loop dispatch
//! at run time to a build compiled for AVX2; every tile width and the portable and
//! AVX2 builds produce the same bits. The LSTM stores its gate matrix transposed and pads its gates to
//! whole vectors.
//!
//! The opt-in `neon-fma` and `x86-fma` features are the only exception. On aarch64
//! `neon-fma` fuses the multiply-add into NEON `fmla`. On x86-64 `x86-fma` fuses the
//! same sites, except the `exp` range reduction, through `+fma` builds of the AVX2
//! kernels and of the per-sample conv, gating and LSTM kernels, dispatched at run
//! time on a CPU with both AVX2 and FMA. Both are off by default and a no-op on other
//! targets. Both change rounding: they stay inside the parity bounds of the design
//! contract but are not bit-identical to the default build.
//!
//! On a CPU without AVX2 and FMA, an `x86-fma` build runs the default build's
//! unfused kernels and gives its bits, at its speed. So `x86-fma` is safe to ship to
//! any x86-64 CPU. Each kernel is generic over its multiply-add, fused or unfused, so
//! one body compiles to every build. Even on an FMA CPU, a WaveNet `process_sample`
//! is ~6% slower under `x86-fma` than in the default build, a known cost of the feature: its per-sample conv
//! and gating calls each dispatch into a `+fma` build the caller cannot inline.
//!
//! In the default build, only the vectorized `tanh` and `sigmoid` change the result:
//! by under `1e-6` on the
//! fixture models driven at 0 dBFS, with the measured error against the reference
//! unchanged. They need arithmetic that rounds every step to `f32`, which x87 does
//! not give, so a 32-bit x86 build without SSE2 (an `i586-*` target) uses `std`'s
//! `tanh` and `exp` instead.
//!
//! ## Attribution
//!
//! This is a derivative work. The algorithm and weight layout are ported from the
//! following projects (see `NOTICE` for license texts):
//!
//! - [neural-amp-modeler] — Steven Atkinson's reference trainer + `.nam` exporter
//!   (Python, MIT). The source of truth for `export_weights` / `export_config`.
//! - [NeuralAmpModelerCore] — the canonical C++ inference library (MIT).
//! - [NeuralAudio] — Mike Oliphant's high-performance C++ NAM/RTNeural runtime,
//!   designed to match NAM Core exactly (MIT). Primary porting reference.
//!
//! [Neural Amp Modeler]: https://www.neuralampmodeler.com/
//! [README]: https://github.com/OpenSauce/nam-rs#performance
//! [neural-amp-modeler]: https://github.com/sdatkinson/neural-amp-modeler
//! [NeuralAmpModelerCore]: https://github.com/sdatkinson/NeuralAmpModelerCore
//! [NeuralAudio]: https://github.com/mikeoliphant/NeuralAudio

mod error;
mod linear;
mod lstm;
mod model;
mod model_runtime;
mod reader;
mod sequential;
mod simd;
mod wavenet;

pub use error::Error;
pub use linear::Linear;
pub use lstm::Lstm;
pub use model::{
    ActivationSpec, Date, FilmConfig, GatingMode, Head1x1Config, Layer1x1Config, LayerArrayConfig,
    LinearConfig, LstmConfig, Metadata, ModelConfig, NamModel, PostStackHeadConfig,
    SequentialConfig, SlimmableConfig, SlimmableSubmodel, WaveNetConfig, DEFAULT_SAMPLE_RATE,
};
pub use model_runtime::{Model, Slimmable};
pub use sequential::Sequential;
pub use wavenet::WaveNet;

/// Compiles the code blocks in `README.md` as doctests so the README cannot drift
/// out of sync with the API. `cfg(doctest)` keeps it out of the rendered docs.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
