//! Real-time Sequential inference: complete models run in series.
//!
//! A Sequential holds no network of its own. It owns its children, each a whole
//! [`Model`] built from a whole `.nam` nested in the file, and passes every block
//! through them in order. The models here are mono in and mono out and run in
//! place, so the chain needs no buffer between two children: each one overwrites
//! the block the one before it left.

use crate::error::Error;
use crate::model::{ModelConfig, NamModel, SequentialConfig};
use crate::model_runtime::Model;

/// Silence is pushed through [`Sequential::prewarm`] in blocks of this many samples,
/// from a buffer on the stack, so prewarming allocates nothing.
const PREWARM_BLOCK: usize = 512;

/// The longest prewarm a chain may have, in samples: what its children need for
/// their own state plus its receptive field ([`Model::prewarm_samples`]). A chain
/// that needs more is refused with [`Error::ConfigTooLarge`].
///
/// [`Model::from_nam`] runs the children over that much silence, so without a
/// ceiling a file could keep the loader busy for as long as its author liked, by
/// stringing together children that are each within their own limits. `2^20` is
/// the ceiling a single WaveNet's prewarm is held to, about 22 seconds at 48 kHz. A
/// real chain is nowhere near it: NAM's standard WaveNet followed by a one-second
/// impulse response settles in about 56,000 samples.
///
/// As with that WaveNet ceiling, this bounds how long the silence is and not what a
/// sample of it costs, which is every child's forward pass and grows with the
/// weights the file carries. The case to know is a long Linear that is not the last
/// child. It is convolved for the whole run, which is at least as long as its own
/// response, so the time to load grows with the square of its taps: a chain of two
/// Linears of `2^17` taps each, far inside the ceiling, takes about two seconds to
/// load in a release build. (A Linear that is last costs nothing here: see
/// [`Sequential::prewarm`].)
const MAX_SETTLE_SAMPLES: usize = 1 << 20;

/// A chain of complete models run in series (NAM Core `Sequential`): the first
/// takes the input, each of the others takes the output of the one before it, and
/// the last gives the output. An amp model followed by a [`Linear`](crate::Linear)
/// impulse response is the case it exists for.
///
/// Built by [`Model::from_nam`]; there is no constructor of its own, because a chain
/// settles as a whole (see below) and not child by child. It is run, reset and
/// queried through [`Model`] like every other architecture.
///
/// # The file
///
/// `config.models` is a list of complete `.nam` files, each with its own `version`,
/// `architecture`, `config` and `weights`. The wrapper's own `weights` are empty. A
/// child may be of any architecture this crate runs, another Sequential included.
///
/// Loading follows NAM Core's rules, with [`Error::UnsupportedFeature`] unless
/// another error is named:
///
/// - **`models` must not be empty.**
/// - **The wrapper's `weights` must be empty**
///   ([`Error::WeightCountMismatch`], expecting none).
/// - **Every stated sample rate must be the same**, the wrapper's and each
///   child's. A rate that is not stated matches anything. A wrapper that states none
///   takes the rate of the first child that has one, and a nested Sequential presents
///   the rate it arrived at that way.
/// - **Every child's `version` is held to the supported range**
///   ([`Error::UnsupportedVersion`], from the loader).
/// - **A child that is not a complete model is not read** ([`Error::Json`], from the
///   loader). That includes the layout Python trainer releases up to 0.13.0
///   export, bare child configs with every child's weights concatenated at the top
///   level, which NAM Core does not read either. The trainer's `main` branch
///   writes complete children.
///
/// A child this crate cannot build fails the whole file with that child's own
/// error. NAM Core also requires each child to take as many channels as the one
/// before it puts out. Every model built here is one channel in and one out, so a
/// child that is not is refused for that, with its own error, before the question
/// of whether it fits its neighbours comes up.
///
/// # What is not here
///
/// - **Other channel shapes.** In NAM Core a chain takes the first child's input
///   channels and gives the last child's output channels, whatever they are. This
///   crate is mono.
/// - **A width dial for a child.** A [`Slimmable`](crate::Slimmable) child runs its
///   last submodel, the full one a container starts on, and
///   [`Model::as_slimmable`] is `None` for the chain. That is NAM Core's behaviour
///   too: its Sequential does not pass `SetSlimmableSize` on to its children.
/// - **A place as a `condition_dsp`.** A Sequential can be a container's submodel or
///   another Sequential's child, but as a WaveNet's `condition_dsp` it is refused,
///   on its own or inside a container. The WaveNet settles what is nested in it
///   over its own prewarm length, which does not cover a chain (see below). NAM
///   Core loads that shape, and v0.6.0 crashes running it when a child is a
///   WaveNet.
///
/// # Settling
///
/// NAM Core prewarms a chain as a chain: it clears every child, then runs silence
/// through all of them in series. The children are not settled one by one, and
/// could not be: on silence a settled model with biases puts out a constant that is
/// not zero, so that constant, not silence, is what the next child rests against.
/// This crate does the same.
///
/// Settling a chain takes two things. Each child's own state has to settle, which
/// takes what the children need on their own, added up. And each child's history
/// has to fill with the resting output of the child before it, which takes the
/// chain's [receptive field](Model::receptive_field) more: an impulse response
/// behind a WaveNet holds the WaveNet's startup transient until that has passed
/// through it. [`Model::prewarm_samples`] is the two together. That much silence is
/// what [`Model::from_nam`] and [`Model::prewarm`] run through the chain, and what
/// a host pushes to settle one it built with
/// [`Model::from_nam_without_prewarm`]. After it more silence changes nothing.
///
/// [`Model::reset`] returns every child to that state by copying it back, without
/// running the chain again.
///
/// # The reference for a chain
///
/// NAM Core counts only the first of the two: its `GetPrewarmSamples()` for a
/// chain is the sum of its children's, which here is
/// `prewarm_samples() - receptive_field()`. It pushes that much silence rounded up
/// to a whole number of buffers, of the size the host reset it with. So whether NAM
/// Core's chain starts settled depends on the host's buffer, and a chain has no
/// single NAM Core start to match.
///
/// The reference this crate matches from the first sample is the settled chain:
///
/// - NAM Core reset with a buffer long enough to settle the chain. Any buffer as
///   long as the chain's `prewarm_samples()` is, and a shorter one can be: that
///   length is a safe upper bound, not the least that will do.
/// - The Python trainer's forward pass, which pads the chain as a whole with its
///   receptive field of silence. In a one-off run on a fixture of this crate, when
///   Sequential was added, the trainer's `main` branch agreed with NAM Core's
///   settled output and not with the output below.
///
/// A NAM Core host that resets with a shorter buffer starts with part of the first
/// child's startup transient still in the later children's histories, and differs
/// from this crate for about the chain's receptive field after a load or a reset.
/// The NAM plugin is such a host: it resets a model with 2048 samples as it loads
/// it. Measured on NAM's standard WaveNet followed by a 6000-tap impulse response,
/// a chain with a prewarm length of 14,185 samples of which NAM Core counts 4093
/// and at that buffer pushes 4096: NAM Core's output is up to `4.4e-3` away from the
/// settled chain's, against a peak of `0.22`, and more than `1e-4` away on 2892 of
/// the first 3437 samples, about 70 ms at 48 kHz. This crate is within `3e-7` of the
/// settled output throughout.
///
/// To start where such a host starts, build the chain with
/// [`Model::from_nam_without_prewarm`], or call [`Model::reset_without_prewarm`],
/// and push silence for NAM Core's count, `prewarm_samples() - receptive_field()`,
/// rounded up to a whole number of the host's buffers. On the chain above that is
/// 4096 samples for a 2048-sample buffer, and it reproduces NAM Core's output for
/// that buffer within the parity bounds. (The count differs from NAM Core's in one
/// case: an LSTM child whose file states no sample rate, which NAM Core counts as
/// one sample. See [`Lstm::prewarm_samples`](crate::Lstm::prewarm_samples).)
#[derive(Debug)]
pub struct Sequential {
    /// The children in processing order. Never empty.
    children: Vec<Model>,
    /// The sum of what the children need for their own state: NAM Core's
    /// `GetPrewarmSamples()` for the chain. Not the whole of what settles it, which
    /// is this plus [`Self::receptive_field`].
    state_prewarm_samples: usize,
    /// The receptive field of the chain as a whole.
    receptive_field: usize,
    /// The expected sample rate of the chain
    pub(crate) expected_sample_rate: f64,
    /// The loudness of the chain, from the wrapper's own metadata
    pub(crate) loudness: Option<f32>,
    /// The input level of the chain in dBu, from the wrapper's own metadata
    pub(crate) input_level_dbu: Option<f32>,
    /// The output level of the chain in dBu, from the wrapper's own metadata
    pub(crate) output_level_dbu: Option<f32>,
}

impl Sequential {
    /// Build every child at its zero-filled starting state. All allocation happens
    /// here. [`Model::from_nam`] then settles the chain.
    pub(crate) fn build(model: &NamModel) -> Result<Self, Error> {
        let cfg = match &model.config {
            ModelConfig::Sequential(cfg) => cfg,
            ModelConfig::WaveNet(_)
            | ModelConfig::Lstm(_)
            | ModelConfig::Linear(_)
            | ModelConfig::Slimmable(_) => {
                return Err(Error::UnsupportedArchitecture(model.architecture.clone()))
            }
        };

        // The wrapper has no parameters. Weights at the top level are what the
        // bare-config layout carried, and nothing here would read them.
        if !model.weights.is_empty() {
            return Err(Error::WeightCountMismatch {
                expected: 0,
                found: model.weights.len(),
            });
        }
        if cfg.models.is_empty() {
            return Err(Error::UnsupportedFeature("empty Sequential".into()));
        }
        check_sample_rates(model, cfg)?;
        // Every child is built, so they share one history budget: check the sum
        // before building any. (Each WaveNet child then checks its own receptive
        // field as it is built.)
        crate::wavenet::check_history_budget(model)?;

        // Each child is built raw, never settled on its own: it is settled, and its
        // settled state captured, as part of the chain. A child is mono in and mono
        // out or `Model::build` has refused it, so adjacent children always agree
        // on the channel count.
        let children = cfg
            .models
            .iter()
            .map(Model::build)
            .collect::<Result<Vec<_>, _>>()?;

        let add = |a: usize, b: usize| a.checked_add(b).ok_or(Error::ConfigTooLarge);
        let mut state_prewarm_samples = 0;
        let mut reach = 0;
        for child in &children {
            // Not `prewarm_samples()`: for a child that is itself a chain that
            // includes its receptive field, which `reach` is about to count.
            state_prewarm_samples = add(state_prewarm_samples, child.state_prewarm_samples())?;
            reach = add(reach, child.receptive_field().saturating_sub(1))?;
        }
        // Each child reaches one sample less far back than its receptive field,
        // which counts the current sample, and the reaches add up: the Python
        // trainer's `1 + sum(rf - 1)`. A child with no receptive field, an LSTM,
        // adds nothing; a chain of nothing else has none. (The trainer counts an
        // LSTM as 1, where this crate says 0, so it would say 1 for that chain.)
        let feed_forward = children.iter().any(|child| child.receptive_field() > 0);
        let receptive_field = add(reach, usize::from(feed_forward))?;
        if add(state_prewarm_samples, receptive_field)? > MAX_SETTLE_SAMPLES {
            return Err(Error::ConfigTooLarge);
        }

        Ok(Self {
            children,
            state_prewarm_samples,
            receptive_field,
            expected_sample_rate: model.expected_sample_rate(),
            loudness: model.loudness(),
            input_level_dbu: model.input_level_dbu(),
            output_level_dbu: model.output_level_dbu(),
        })
    }

    /// Number of children in the chain.
    pub fn len(&self) -> usize {
        self.children.len()
    }

    /// Always `false` (a built chain has at least one child).
    pub fn is_empty(&self) -> bool {
        self.children.is_empty()
    }

    /// Run a block through every child in turn, in place. Allocation-free.
    pub(crate) fn process_buffer(&mut self, io: &mut [f32]) {
        for child in &mut self.children {
            child.process_buffer(io);
        }
    }

    /// Run one sample through every child in turn. Allocation-free.
    pub(crate) fn process_sample(&mut self, x: f32) -> f32 {
        self.children
            .iter_mut()
            .fold(x, |sample, child| child.process_sample(sample))
    }

    /// How much silence settles the chain, and what [`Sequential::prewarm`] pushes:
    /// what the children need for their own state, then the chain's receptive
    /// field, for each child's history to fill with the resting output of the one
    /// before it. See "Settling" on the type.
    pub(crate) fn prewarm_samples(&self) -> usize {
        // Within `MAX_SETTLE_SAMPLES`, as `build` checked.
        self.state_prewarm_samples + self.receptive_field
    }

    /// The sum of what the children need for their own state, which is the whole of
    /// what NAM Core counts for a chain (its `GetPrewarmSamples()`). A chain that
    /// has this one as a child adds this, and not [`Sequential::prewarm_samples`],
    /// to its own: the receptive field is counted once, for the outermost chain.
    pub(crate) fn state_prewarm_samples(&self) -> usize {
        self.state_prewarm_samples
    }

    /// The receptive field of the chain: one more than the children reach back
    /// between them, or `0` when none of them has a receptive field.
    pub(crate) fn receptive_field(&self) -> usize {
        self.receptive_field
    }

    /// Settle the chain against silence: [`Sequential::prewarm_samples`] zeros,
    /// through every child in series. See "Settling" on the type.
    pub(crate) fn prewarm(&mut self) {
        let mut left = self.prewarm_samples();
        let Some((last, rest)) = self.children.split_last_mut() else {
            return;
        };
        let mut silence = [0.0_f32; PREWARM_BLOCK];
        while left > 0 {
            let n = left.min(PREWARM_BLOCK);
            let block = &mut silence[..n];
            // The children run in place, so the block has to be zeroed again.
            block.fill(0.0);
            for child in rest.iter_mut() {
                child.process_buffer(block);
            }
            // Nothing reads what the last child puts out here. A Linear's state is
            // its input alone, so it takes the input in and skips the convolution:
            // the same state, and for a long impulse response behind an amp model
            // the difference between a prewarm of milliseconds and one of seconds.
            match &mut *last {
                Model::Linear(linear) => linear.absorb(block),
                other => other.process_buffer(block),
            }
            left -= n;
        }
    }

    /// Remember every child's current state as the settled state. Allocates
    /// (construction only).
    pub(crate) fn capture_settled(&mut self) {
        self.children.iter_mut().for_each(Model::capture_settled);
    }

    /// Return every child to the settled state. Allocation-free.
    pub(crate) fn restore_settled(&mut self) {
        self.children.iter_mut().for_each(Model::restore_settled);
    }

    /// Return every child to its zero-filled starting state. Allocation-free.
    pub(crate) fn reset_without_prewarm(&mut self) {
        self.children
            .iter_mut()
            .for_each(Model::reset_without_prewarm);
    }
}

/// Whether `model` is a Sequential, or a container that holds one at any depth: the
/// shapes [`Model::from_nam_conditioning`] refuses as a `condition_dsp`.
pub(crate) fn is_or_contains_sequential(model: &NamModel) -> bool {
    match &model.config {
        ModelConfig::Sequential(_) => true,
        ModelConfig::Slimmable(cfg) => cfg
            .submodels
            .iter()
            .any(|submodel| is_or_contains_sequential(&submodel.model)),
        ModelConfig::WaveNet(_) | ModelConfig::Lstm(_) | ModelConfig::Linear(_) => false,
    }
}

/// Refuse a chain whose stated sample rates differ, with
/// [`Error::UnsupportedFeature`]: NAM Core's `resolve_expected_sample_rate`.
///
/// The rate to agree on is the wrapper's, or without one the first that a child
/// presents. Every child that presents a rate after that has to present the same
/// one. A child that presents none is passed over, so an unknown rate matches
/// anything, on either side. (What a child presents is its own stated rate, except
/// that a nested Sequential that states none presents the rate it resolved from its
/// own children.)
fn check_sample_rates(model: &NamModel, cfg: &SequentialConfig) -> Result<(), Error> {
    let mut resolved = model.known_sample_rate();
    for (i, child) in cfg.models.iter().enumerate() {
        let Some(rate) = child.resolved_sample_rate() else {
            continue;
        };
        match resolved {
            None => resolved = Some(rate),
            Some(expected) if expected != rate => {
                return Err(Error::UnsupportedFeature(format!(
                    "Sequential child {i} has a different sample rate ({rate} Hz) from \
                     the rest of the chain ({expected} Hz)"
                )));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    /// The committed Sequential fixtures: a WaveNet then a Linear, an LSTM then a
    /// Linear, one of each, a chain whose LSTM does not start settled, and a chain
    /// of a container and another chain.
    const FIXTURES: [&str; 5] = [
        "sequential_wavenet_linear.nam",
        "sequential_lstm_linear.nam",
        "sequential_three.nam",
        "sequential_unsettled.nam",
        "sequential_nested.nam",
    ];

    fn fixture(name: &str) -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {name}: {e}"))
    }

    fn parse(file: &Value) -> NamModel {
        NamModel::from_json_str(&file.to_string()).expect("parse")
    }

    fn build(name: &str) -> Model {
        Model::from_nam(&parse(&fixture(name))).unwrap_or_else(|e| panic!("build {name}: {e:?}"))
    }

    /// A Sequential file around `models`, at 48 kHz.
    fn sequential(models: Vec<Value>) -> Value {
        json!({
            "version": "0.7.0",
            "architecture": "Sequential",
            "config": { "models": models },
            "weights": [],
            "sample_rate": 48000,
        })
    }

    /// A one-layer LSTM with the weights it asks for, which states no sample rate.
    fn tiny_lstm() -> Value {
        json!({
            "version": "0.5.4", "architecture": "LSTM",
            "config": { "input_size": 1, "hidden_size": 1, "num_layers": 1 },
            "weights": [1.0,0.0, 0.0,0.0, 2.0,0.0, 0.0,0.0, 0.0,0.0,0.0,0.0, 0.0, 0.0, 3.0, 0.5],
        })
    }

    /// A Linear with these taps, which states no sample rate.
    fn tiny_linear(taps: &[f32]) -> Value {
        json!({
            "version": "0.5.4", "architecture": "Linear",
            "config": { "receptive_field": taps.len(), "bias": false },
            "weights": taps,
        })
    }

    fn with_rate(mut file: Value, rate: Value) -> Value {
        match rate {
            Value::Null => {
                file.as_object_mut().unwrap().remove("sample_rate");
            }
            rate => file["sample_rate"] = rate,
        }
        file
    }

    /// A deterministic signal with no pattern a wrong state could hide behind.
    fn signal(len: usize) -> Vec<f32> {
        let mut state = 0x2545_f491_u32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                0.5 * ((state >> 8) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect()
    }

    #[test]
    fn from_nam_builds_a_sequential() {
        let model = build("sequential_three.nam");
        let Model::Sequential(chain) = &model else {
            panic!("expected a Sequential, got {model:?}");
        };
        assert_eq!(chain.len(), 3);
        assert!(!chain.is_empty());
        assert!(model.as_slimmable().is_none());
    }

    #[test]
    fn a_chain_runs_its_children_in_order_each_on_the_last_ones_output() {
        // Two delays compose into their sum, and gains multiply: x -> 2x one sample
        // late -> 3 times that, two samples later still.
        let file = sequential(vec![
            tiny_linear(&[0.0, 2.0]),
            tiny_linear(&[0.0, 0.0, 3.0]),
        ]);
        let mut model = Model::from_nam(&parse(&file)).expect("build");
        let mut io = [1.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        model.process_buffer(&mut io);
        assert_eq!(io, [0.0, 0.0, 0.0, 6.0, 3.0, 0.0]);

        // Order matters as soon as a child is not linear: an LSTM then a gain is
        // not the gain then the LSTM.
        let run = |models: Vec<Value>| {
            let mut model = Model::from_nam(&parse(&sequential(models))).expect("build");
            let mut io = [0.25_f32; 8];
            model.process_buffer(&mut io);
            io
        };
        let lstm_first = run(vec![tiny_lstm(), tiny_linear(&[4.0])]);
        let gain_first = run(vec![tiny_linear(&[4.0]), tiny_lstm()]);
        assert_ne!(lstm_first, gain_first);

        // And a chain of one is its child.
        let mut alone = Model::from_nam(&parse(&tiny_lstm())).expect("build");
        let mut want = [0.25_f32; 8];
        alone.process_buffer(&mut want);
        assert_eq!(run(vec![tiny_lstm()]), want);
    }

    #[test]
    fn blocks_of_any_size_equal_the_per_sample_path() {
        // The chain adds nothing of its own to either path: it calls the same one
        // on each child, and the children share one state between their two paths.
        // So the chain's paths agree as its children's do, and can be mixed
        // mid-stream. An LSTM's block path is a loop over its per-sample one and a
        // Linear's per-sample path is a block of one, both bit for bit. A WaveNet's
        // two paths are held to `1e-5` by its own test, and so is a chain with one.
        for name in FIXTURES {
            let has_wavenet = !matches!(
                name,
                "sequential_lstm_linear.nam" | "sequential_unsettled.nam"
            );
            let assert_same = |got: &[f32], want: &[f32], what: &str| {
                if !has_wavenet {
                    assert_eq!(got, want, "{name}: {what}");
                }
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (g - w).abs() < 1e-5,
                        "{name}, {what}, sample {i}: block {g}, per-sample {w}"
                    );
                }
            };
            let x = signal(2 * 1024 + 77);

            let mut per_sample = build(name);
            let want: Vec<f32> = x.iter().map(|&s| per_sample.process_sample(s)).collect();

            let mut whole = build(name);
            let mut got = x.clone();
            whole.process_buffer(&mut got);
            assert_same(&got, &want, "one call");

            let mut mixed = build(name);
            let mut got = Vec::with_capacity(x.len());
            let sizes = [1024, 1, 700, 1029, 3, 64, 0, 511];
            let mut rest = &x[..];
            for (i, &size) in sizes.iter().cycle().enumerate() {
                if rest.is_empty() {
                    break;
                }
                let (now, later) = rest.split_at(size.min(rest.len()));
                if i % 3 == 2 {
                    got.extend(now.iter().map(|&s| mixed.process_sample(s)));
                } else {
                    let mut block = now.to_vec();
                    mixed.process_buffer(&mut block);
                    got.extend(block);
                }
                rest = later;
            }
            assert_same(&got, &want, "mixed");
        }
    }

    #[test]
    fn prewarm_samples_is_the_childrens_own_plus_the_chains_receptive_field() {
        // What the children need for their own state is NAM Core's count for the
        // chain (pinned against it in tests/prewarm.rs). What settles the chain is
        // that and its receptive field.
        let wavenet = build("reference.nam").prewarm_samples();
        let lstm = build("reference_lstm.nam").prewarm_samples();
        assert_eq!(build("linear_short.nam").prewarm_samples(), 0);

        let chain = build("sequential_wavenet_linear.nam");
        assert_eq!(chain.state_prewarm_samples(), wavenet);
        assert_eq!(chain.prewarm_samples(), wavenet + chain.receptive_field());

        let chain = build("sequential_three.nam");
        assert_eq!(chain.state_prewarm_samples(), wavenet + lstm);
        assert_eq!(
            chain.prewarm_samples(),
            wavenet + lstm + chain.receptive_field()
        );

        // For every other model the two are one number.
        for name in [
            "reference.nam",
            "reference_lstm.nam",
            "linear_short.nam",
            "slimmable_container.nam",
        ] {
            let model = build(name);
            assert_eq!(
                model.state_prewarm_samples(),
                model.prewarm_samples(),
                "{name}"
            );
        }
    }

    #[test]
    fn a_chain_in_a_chain_counts_its_receptive_field_once() {
        // The receptive field of the inner chain is part of the outer one's. Were
        // the outer chain to add up its children's `prewarm_samples()`, the inner
        // chain's would be in the sum twice.
        let taps = |n: usize| tiny_linear(&vec![0.5; n]);
        let lstm = || with_rate(tiny_lstm(), json!(48000));
        let inner = sequential(vec![lstm(), taps(5)]);
        let nested = Model::from_nam(&parse(&sequential(vec![inner, taps(7)]))).expect("build");
        let flat =
            Model::from_nam(&parse(&sequential(vec![lstm(), taps(5), taps(7)]))).expect("build");
        assert_eq!(flat.receptive_field(), 4 + 6 + 1);
        assert_eq!(flat.state_prewarm_samples(), 24_000);
        assert_eq!(flat.prewarm_samples(), 24_000 + 11);
        assert_eq!(nested.receptive_field(), flat.receptive_field());
        assert_eq!(nested.state_prewarm_samples(), flat.state_prewarm_samples());
        assert_eq!(nested.prewarm_samples(), flat.prewarm_samples());

        // The same through a container: a chain as the submodel of a container that
        // is itself a child. The container reports its active submodel's lengths.
        let container = json!({
            "version": "0.7.0", "architecture": "SlimmableContainer", "sample_rate": 48000,
            "config": { "submodels": [
                { "max_value": 1.0, "model": sequential(vec![lstm(), taps(5)]) },
            ]},
            "weights": [],
        });
        let alone = Model::from_nam(&parse(&container)).expect("build container");
        assert_eq!(alone.prewarm_samples(), 24_000 + 5);
        assert_eq!(alone.state_prewarm_samples(), 24_000);
        let through =
            Model::from_nam(&parse(&sequential(vec![container, taps(7)]))).expect("build");
        assert_eq!(through.prewarm_samples(), flat.prewarm_samples());
    }

    #[test]
    fn receptive_field_adds_up_each_childs_reach() {
        let rf = |models: Vec<Value>| {
            Model::from_nam(&parse(&sequential(models)))
                .expect("build")
                .receptive_field()
        };
        // One child: its own.
        assert_eq!(rf(vec![tiny_linear(&[1.0; 5])]), 5);
        // 4 back, then 6 back, and the current sample.
        assert_eq!(rf(vec![tiny_linear(&[1.0; 5]), tiny_linear(&[1.0; 7])]), 11);
        // A one-tap child reaches nowhere.
        assert_eq!(rf(vec![tiny_linear(&[1.0]), tiny_linear(&[1.0; 7])]), 7);
        // An LSTM has no receptive field and adds none.
        assert_eq!(rf(vec![tiny_lstm(), tiny_linear(&[1.0; 7])]), 7);
        assert_eq!(rf(vec![tiny_lstm(), tiny_lstm()]), 0);
        // A chain inside a chain counts as the filter it is.
        assert_eq!(
            rf(vec![
                with_rate(
                    sequential(vec![tiny_linear(&[1.0; 5]), tiny_linear(&[1.0; 7])]),
                    Value::Null
                ),
                tiny_linear(&[1.0; 3]),
            ]),
            13
        );
    }

    #[test]
    fn calibration_is_the_wrappers_own_not_a_childs() {
        // Both children of this fixture's chain carry a loudness of their own; the
        // wrapper has no metadata, so the chain reports none. NAM Core applies the
        // wrapper's block to the wrapper and each child's to that child.
        let model = build("sequential_lstm_linear.nam");
        assert_eq!(model.loudness(), None);
        assert_eq!(model.input_level_dbu(), None);
        assert_eq!(model.output_level_dbu(), None);

        let mut file = fixture("sequential_lstm_linear.nam");
        assert!(file["config"]["models"][0]["metadata"]["loudness"].is_number());
        file["metadata"] =
            json!({"loudness": -1.0, "input_level_dbu": 2.0, "output_level_dbu": 3.0});
        let nam = parse(&file);
        let model = Model::from_nam(&nam).expect("build");
        assert_eq!(model.loudness(), Some(-1.0));
        assert_eq!(model.input_level_dbu(), Some(2.0));
        assert_eq!(model.output_level_dbu(), Some(3.0));
        assert_eq!(model.loudness(), nam.loudness());
    }

    #[test]
    fn expected_sample_rate_is_the_wrappers_or_else_the_first_childs() {
        let rate = |file: &Value| {
            let nam = parse(file);
            let model = Model::from_nam(&nam).expect("build");
            // The file and the model built from it agree.
            assert_eq!(model.expected_sample_rate(), nam.expected_sample_rate());
            model.expected_sample_rate()
        };
        let lstm_at = |hz: Value| with_rate(tiny_lstm(), hz);

        // The wrapper's own.
        let own = with_rate(sequential(vec![tiny_lstm()]), json!(44100));
        assert_eq!(rate(&own), 44_100.0);
        // None of its own: the first child that states one.
        let from_children = with_rate(
            sequential(vec![tiny_lstm(), lstm_at(json!(96000)), tiny_lstm()]),
            Value::Null,
        );
        assert_eq!(rate(&from_children), 96_000.0);
        // Through a nested chain that states none either.
        let inner = with_rate(sequential(vec![lstm_at(json!(96000))]), Value::Null);
        let two_deep = with_rate(sequential(vec![tiny_lstm(), inner]), Value::Null);
        assert_eq!(rate(&two_deep), 96_000.0);
        // NAM Core writes an unknown rate as -1: a wrapper that says so states none.
        let minus_one = with_rate(sequential(vec![lstm_at(json!(96000))]), json!(-1));
        assert_eq!(rate(&minus_one), 96_000.0);
        // Nobody states one: the default.
        let none = with_rate(sequential(vec![tiny_lstm()]), Value::Null);
        assert_eq!(rate(&none), crate::model::DEFAULT_SAMPLE_RATE);
        // The committed chain that states none: its children are at 48 kHz.
        assert_eq!(rate(&fixture("sequential_three.nam")), 48_000.0);
    }

    #[test]
    fn a_container_child_runs_at_its_full_size_and_offers_no_dial() {
        // `sequential_nested.nam` starts with a container of a Linear (below 0.5)
        // and a WaveNet. The same chain with that WaveNet in the container's place
        // is the same model, bit for bit.
        let mut nested = build("sequential_nested.nam");
        assert!(nested.as_slimmable().is_none());
        assert!(nested.as_slimmable_mut().is_none());

        let mut file = fixture("sequential_nested.nam");
        let full = file["config"]["models"][0]["config"]["submodels"][1]["model"].take();
        file["config"]["models"][0] = full;
        let mut flat = Model::from_nam(&parse(&file)).expect("build");

        let x = signal(600);
        let (mut got, mut want) = (x.clone(), x);
        nested.process_buffer(&mut got);
        flat.process_buffer(&mut want);
        assert_eq!(got, want);
    }

    #[test]
    fn a_nested_chain_is_the_flat_chain() {
        // NAM Core agrees: it gives the same output for both (checked on the oracle).
        let file = fixture("sequential_three.nam");
        let children = file["config"]["models"].as_array().unwrap().clone();
        let inner = sequential(children[..2].to_vec());
        let nested = sequential(vec![inner, children[2].clone()]);

        let mut nested = Model::from_nam(&parse(&nested)).expect("build nested");
        let mut flat = build("sequential_three.nam");
        assert_eq!(nested.prewarm_samples(), flat.prewarm_samples());
        assert_eq!(nested.state_prewarm_samples(), flat.state_prewarm_samples());
        assert_eq!(nested.receptive_field(), flat.receptive_field());

        let x = signal(600);
        let (mut got, mut want) = (x.clone(), x);
        nested.process_buffer(&mut got);
        flat.process_buffer(&mut want);
        assert_eq!(got, want);
    }

    #[test]
    fn the_other_constructors_refuse_a_sequential_file() {
        let nam = parse(&fixture("sequential_wavenet_linear.nam"));
        for result in [
            crate::WaveNet::new(&nam).map(drop),
            crate::Lstm::new(&nam).map(drop),
            crate::Linear::new(&nam).map(drop),
        ] {
            assert!(
                matches!(&result, Err(Error::UnsupportedArchitecture(a)) if a == "Sequential"),
                "{result:?}"
            );
        }
        let lstm = parse(&tiny_lstm());
        assert!(matches!(
            Sequential::build(&lstm),
            Err(Error::UnsupportedArchitecture(a)) if a == "LSTM"
        ));
    }

    #[test]
    fn a_chain_that_would_take_too_long_to_settle_is_too_large() {
        // Each LSTM is within its own limit, half a second at 768 kHz. The chain
        // runs all of them over the sum, and three of those pass `2^20` samples.
        let slow = || with_rate(tiny_lstm(), json!(768_000));
        let chain = |n: usize| with_rate(sequential(vec![slow(); n]), json!(768_000));
        assert_eq!(
            Model::from_nam(&parse(&chain(1)))
                .expect("one fits")
                .prewarm_samples(),
            384_000
        );
        // Three of them are 1,152,000 samples, past the `2^20` ceiling.
        for build in [Model::from_nam, Model::from_nam_without_prewarm] {
            assert!(matches!(
                build(&parse(&chain(3))),
                Err(Error::ConfigTooLarge)
            ));
        }

        // The receptive field counts toward it as well: two Linears whose taps add
        // up to one sample past the ceiling, though no prewarm length says so.
        let long = |taps: usize| tiny_linear(&vec![0.0; taps]);
        let half = MAX_SETTLE_SAMPLES / 2;
        let over = parse(&sequential(vec![long(half + 1), long(half + 1)]));
        assert!(matches!(Model::from_nam(&over), Err(Error::ConfigTooLarge)));
        // Each is far inside the ceiling on its own, and loads.
        let alone = Model::from_nam(&parse(&long(half + 1))).expect("one Linear");
        assert_eq!(alone.receptive_field(), half + 1);
    }

    #[test]
    fn a_long_response_at_the_end_of_a_chain_is_not_convolved_to_settle_it() {
        // 200,000 taps behind an LSTM that prewarms for 24,000 samples: settling
        // runs the chain over 224,000 samples of silence. Convolving the response
        // over those would be 45 billion multiplies, minutes in a debug build. The
        // last child's output is not needed, so it only takes its input in, and
        // this test finishes at once. The state is the one convolving would leave:
        // the Linear's history is the LSTM's resting output, a constant.
        let taps = 200_000;
        let response: Vec<f32> = (0..taps).map(|k| 1.0 / (1.0 + k as f32)).collect();
        let file = sequential(vec![
            with_rate(tiny_lstm(), json!(48000)),
            tiny_linear(&response),
        ]);
        let mut model = Model::from_nam(&parse(&file)).expect("build");
        assert_eq!(model.prewarm_samples(), 24_000 + taps);
        assert_eq!(model.receptive_field(), taps);

        let mut lstm =
            Model::from_nam(&parse(&with_rate(tiny_lstm(), json!(48000)))).expect("build");
        let rest = lstm.process_sample(0.0);
        assert_ne!(rest, 0.0, "the LSTM must not rest at zero for this to bite");
        let want: f64 = response
            .iter()
            .map(|&w| f64::from(w) * f64::from(rest))
            .sum();
        let got = f64::from(model.process_sample(0.0));
        assert!(
            (got - want).abs() <= 1e-4 * want.abs(),
            "got {got}, want {want}"
        );
    }
}
