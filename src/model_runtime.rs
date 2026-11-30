//! Architecture-agnostic runtime: [`Model`] dispatches over the `.nam`'s declared
//! architecture so consumers run any supported model without branching.

use crate::error::Error;
use crate::linear::Linear;
use crate::lstm::Lstm;
use crate::model::{ModelConfig, NamModel, SlimmableConfig};
use crate::sequential::Sequential;
use crate::wavenet::WaveNet;

/// A runnable NAM model of any supported architecture.
///
/// Build with [`Model::from_nam`]; then call [`Model::process_buffer`] on the audio
/// thread. The model comes back prewarmed (settled against silence), as it does from
/// NAM Core, and [`Model::reset`] returns it to that state. `#[non_exhaustive]` so
/// future architectures don't break downstream `match`es.
#[non_exhaustive]
#[derive(Debug)]
pub enum Model {
    /// A WaveNet model. Boxed so the enum's variants are similarly sized (a `WaveNet`
    /// carries many pre-allocated scratch buffers); the indirection is one pointer
    /// hop off the build path, not the per-sample hot loop.
    WaveNet(Box<WaveNet>),
    /// An LSTM model.
    Lstm(Lstm),
    /// A Linear model: an impulse response.
    Linear(Linear),
    /// A width-selectable container of submodels.
    Slimmable(Slimmable),
    /// A chain of complete models run in series.
    Sequential(Sequential),
}

/// A width-selectable set of pre-built submodels (NAM Core `SlimmableContainer`).
///
/// All submodels are built up front, so switching the active one is real-time-safe,
/// with no allocation and no rebuild: a single index write, plus a copy of the
/// incoming submodel's settled state when the switch resets it. The container itself
/// holds no weights and does no DSP.
///
/// Each submodel keeps its own streaming state, and only the active one is fed
/// audio; as in NAM Core, the inactive submodels are not cross-fed. What happens to
/// that state on a switch is where the two ways of switching differ:
///
/// - [`select`](Self::select) and [`set_slim_size`](Self::set_slim_size) leave it
///   alone. A submodel that is switched back to resumes from wherever it was left,
///   possibly minutes earlier, so its first samples are a short transient that
///   depends on that old state.
/// - [`select_and_reset`](Self::select_and_reset) and
///   [`set_slim_size_and_reset`](Self::set_slim_size_and_reset) reset the incoming
///   submodel first, so it starts from the settled state every time. **This is what
///   NAM Core does**: its `SetSlimmableSize` resets the submodel it is about to
///   activate. The switch is still a start from silence, but it is the same start
///   on every switch. (`select_and_reset` lists the two cases where the reset
///   itself is not NAM Core's to the letter.)
///
/// [`Model::from_nam`] and [`Model::reset`] settle every submodel, not only the
/// active one, so the first switch to each one lands on an already settled submodel
/// whichever way is used.
#[derive(Debug)]
pub struct Slimmable {
    submodels: Vec<Model>,
    max_values: Vec<f32>,
    active: usize,
    expected_sample_rate: f64,
    input_level_dbu: Option<f32>,
    output_level_dbu: Option<f32>,
    loudness: Option<f32>,
}

impl Slimmable {
    /// Number of submodels.
    pub fn len(&self) -> usize {
        self.submodels.len()
    }

    /// Always `false` (a built container has at least one submodel).
    pub fn is_empty(&self) -> bool {
        self.submodels.is_empty()
    }

    /// Index of the currently-active submodel.
    pub fn active_index(&self) -> usize {
        self.active
    }

    /// The width-dial values at which the active submodel changes: every submodel's
    /// `max_value` except the last, in submodel order. Mirrors NAM Core's
    /// `GetSlimmableSizeBreakpoints()`.
    ///
    /// There is one fewer breakpoint than there are submodels ([`len`](Self::len)),
    /// so a single-submodel container has none. The last threshold is left out, as
    /// in NAM Core, because the last submodel takes every value the others do not:
    /// its own `max_value` is not a boundary the dial can cross.
    ///
    /// The values are the file's own, unmodified, and they ascend: like NAM Core,
    /// [`Model::from_nam`] refuses a container whose `max_value`s are not in strictly
    /// ascending order. Breakpoint `i` is therefore the smallest value for which
    /// [`set_slim_size`](Self::set_slim_size) activates submodel `i + 1`, and
    /// anything below it activates an earlier submodel: a host can use them to snap
    /// a width control to the submodel boundaries, or to label its steps.
    ///
    /// Borrows the stored thresholds: no allocation, real-time-safe.
    pub fn size_breakpoints(&self) -> &[f32] {
        // A built container always has at least one submodel, so this cannot underflow.
        &self.max_values[..self.max_values.len() - 1]
    }

    /// Select a submodel by index, clamping out-of-range to the last (full) submodel
    /// — mirroring NAM Core's "else last" leniency. Real-time-safe.
    ///
    /// The submodel's state is left as it is, so one that has been active before
    /// resumes from where it stopped. To start it from the settled state instead, as
    /// NAM Core does on a switch, use [`select_and_reset`](Self::select_and_reset).
    pub fn select(&mut self, index: usize) {
        self.active = index.min(self.submodels.len() - 1);
    }

    /// Select a submodel by index like [`select`](Self::select), but reset it before
    /// it becomes active, so it starts from the settled state instead of resuming
    /// from wherever it was last left. Out-of-range clamps to the last (full)
    /// submodel, as in `select`.
    ///
    /// This is the opt-in for NAM Core's switching behaviour: its
    /// `ContainerModel::SetSlimmableSize` resets the incoming submodel before
    /// publishing the new active index. Reach for it when a host wants a switch to
    /// sound the same every time rather than depend on what the submodel was fed the
    /// last time it was active.
    ///
    /// Which submodel is reset, and when, is as in NAM Core:
    ///
    /// - **Only the incoming submodel is reset.** The one being switched away from,
    ///   and every other, keeps its state.
    /// - **Nothing happens if the submodel is already active** (after clamping). The
    ///   audio in flight is not interrupted. ([`Model::reset`] does reset the active
    ///   submodel, along with every other one in the container.)
    ///
    /// The reset itself is what [`Model::reset`] does, applied to that one submodel:
    /// it returns to the prewarmed state, settled against silence, that
    /// [`Model::from_nam`] built it in. That differs from NAM Core in two cases:
    ///
    /// - **An LSTM submodel.** NAM Core's reset does not clear an LSTM's hidden and
    ///   cell state: it runs the prewarm's half second of silence through whatever
    ///   state the submodel was left in. Here the submodel returns to the same
    ///   settled state every time. The two agree as far as that half second makes
    ///   the LSTM forget its old state.
    /// - **A container built with [`Model::from_nam_without_prewarm`].** The incoming
    ///   submodel still returns to the settled state, where NAM Core with prewarm
    ///   switched off does not prewarm on a switch. There is no variant of this
    ///   method that resets to the zero-filled state. Such a container therefore
    ///   ends up mixed: the submodels that have been switched to this way are
    ///   settled, and the others, including the one that was active from the start,
    ///   are still zero-filled. [`Model::reset`] settles all of them, and
    ///   [`Model::reset_without_prewarm`] zero-fills all of them.
    ///
    /// Real-time-safe: no allocation, no locks, no system calls. The reset copies
    /// back the settled state captured at load and does not run the model, so it is
    /// not a forward pass over [`Model::prewarm_samples`] samples. It is more than
    /// the single index write `select` is, though: its cost is a copy the size of the
    /// incoming submodel's state.
    pub fn select_and_reset(&mut self, index: usize) {
        let index = index.min(self.submodels.len() - 1);
        if index == self.active {
            return;
        }
        // Reset first, publish second: the submodel is clean before it can be run.
        self.submodels[index].reset();
        self.active = index;
    }

    /// Set the width dial: activate the first submodel whose `max_value` exceeds
    /// `value`, else the last (full) submodel. Real-time-safe.
    ///
    /// This picks the same submodel as NAM Core's `SetSlimmableSize`, but unlike NAM
    /// Core it does not reset the submodel it switches to: one that has been active
    /// before resumes from where it stopped. See [`select`](Self::select). For NAM
    /// Core's behaviour, use [`set_slim_size_and_reset`](Self::set_slim_size_and_reset).
    pub fn set_slim_size(&mut self, value: f32) {
        self.active = self.index_for_slim_size(value);
    }

    /// Set the width dial like [`set_slim_size`](Self::set_slim_size), but reset the
    /// submodel it switches to before that submodel becomes active. This is the
    /// counterpart of NAM Core's `ContainerModel::SetSlimmableSize`: the same choice
    /// of submodel, reset before it takes over.
    ///
    /// It is [`select_and_reset`](Self::select_and_reset) with the submodel chosen
    /// by dial value instead of by index, and behaves the same way: only the
    /// incoming submodel is reset, to the settled state [`Model::reset`] gives. A
    /// `value` that maps to the submodel already active changes nothing, so moving
    /// the dial between two [breakpoints](Self::size_breakpoints) does not disturb
    /// the audio in flight; only crossing one resets anything.
    ///
    /// Real-time-safe on the same terms as `select_and_reset`: no allocation, no
    /// locks, no system calls, and no forward pass, at the cost of a copy the size of
    /// the incoming submodel's state when the submodel changes.
    pub fn set_slim_size_and_reset(&mut self, value: f32) {
        self.select_and_reset(self.index_for_slim_size(value));
    }

    /// The submodel a dial `value` maps to: the first whose `max_value` exceeds it,
    /// else the last. NAM Core's `_get_index_for_slimmable_size`.
    fn index_for_slim_size(&self, value: f32) -> usize {
        self.max_values
            .iter()
            .position(|&m| m > value)
            .unwrap_or(self.submodels.len() - 1)
    }
}

impl Model {
    /// Build the runtime matching `model.architecture`. All allocation happens here.
    ///
    /// The model comes back **prewarmed**: settled against silence, so its first
    /// output samples are already what the model produces once it has been running,
    /// and match NAM Core from the first sample. NAM Core's `Reset()` does the same.
    /// See [`Model::prewarm`] for what that means and why it matters. Every submodel
    /// of a [`Slimmable`] container is settled, not only the active one. A
    /// [`Sequential`] chain is settled as a chain, the silence passing through its
    /// children in series, and it matches NAM Core where NAM Core is settled too,
    /// which takes a host buffer long enough: see "The reference for a chain" on
    /// [`Sequential`].
    ///
    /// Settling runs the forward pass over [`prewarm_samples`](Self::prewarm_samples)
    /// samples of silence, once, here. The settled state is kept, so
    /// [`Model::reset`] can return to it without running the model again.
    ///
    /// For a model that starts from zero-filled history instead, as every model did
    /// up to and including 0.4.1, use [`Model::from_nam_without_prewarm`].
    pub fn from_nam(model: &NamModel) -> Result<Self, Error> {
        let mut built = Self::build(model)?;
        built.settle();
        Ok(built)
    }

    /// Build the runtime like [`Model::from_nam`], but leave it **un-prewarmed**: at
    /// its zero-filled starting state (for an LSTM, the initial hidden and cell state
    /// stored in the file).
    ///
    /// This is what `from_nam` returned up to and including 0.4.1, and what NAM Core
    /// gives with prewarm switched off. The model's opening samples are then a
    /// startup transient: [`receptive_field`](Self::receptive_field) samples for a
    /// WaveNet, and up to about half a second for an LSTM whose stored initial state
    /// is not already settled. Reach for it when you need output identical to 0.4.1,
    /// or when you are comparing against a reference that starts from zero history.
    /// (A Linear has nothing to prewarm, so for one this is the same model as
    /// `from_nam`.)
    ///
    /// Pushing [`prewarm_samples`](Self::prewarm_samples) samples of silence through
    /// the model built here gives the model `from_nam` builds, on every
    /// architecture. For a [`Sequential`] a shorter run is also how to get the start
    /// a NAM Core host with a short buffer gives, where that is what is wanted: see
    /// "The reference for a chain" on that type.
    ///
    /// Its counterpart for resetting is [`Model::reset_without_prewarm`]. The settled
    /// state is still worked out here, so [`Model::reset`] and [`Model::prewarm`]
    /// remain available and cost the same as on any other model.
    pub fn from_nam_without_prewarm(model: &NamModel) -> Result<Self, Error> {
        let mut built = Self::build(model)?;
        built.settle();
        built.reset_without_prewarm();
        Ok(built)
    }

    /// Build the runtime at its zero-filled starting state, with no settled state
    /// captured yet. A container's submodels and a chain's children are built the
    /// same way; [`Model::settle`] then settles each submodel, and a chain as a
    /// whole.
    pub(crate) fn build(model: &NamModel) -> Result<Self, Error> {
        match &model.config {
            ModelConfig::WaveNet(_) => Ok(Model::WaveNet(Box::new(WaveNet::new(model)?))),
            ModelConfig::Lstm(_) => Ok(Model::Lstm(Lstm::new(model)?)),
            ModelConfig::Linear(_) => Ok(Model::Linear(Linear::new(model)?)),
            ModelConfig::Sequential(_) => Ok(Model::Sequential(Sequential::build(model)?)),
            ModelConfig::Slimmable(cfg) => {
                if cfg.submodels.is_empty() {
                    return Err(Error::UnsupportedFeature("empty SlimmableContainer".into()));
                }
                check_container(model, cfg)?;
                // Every submodel is built, so they share one history budget: check
                // the sum before building any. (Each WaveNet submodel then checks
                // its own receptive field as it is built.)
                crate::wavenet::check_history_budget(model)?;
                let mut submodels = Vec::with_capacity(cfg.submodels.len());
                let mut max_values = Vec::with_capacity(cfg.submodels.len());
                for sm in &cfg.submodels {
                    submodels.push(Model::build(&sm.model)?);
                    max_values.push(sm.max_value);
                }
                let active = submodels.len() - 1; // default = full
                Ok(Model::Slimmable(Slimmable {
                    submodels,
                    max_values,
                    active,
                    expected_sample_rate: model.expected_sample_rate(),
                    loudness: model.loudness(),
                    input_level_dbu: model.input_level_dbu(),
                    output_level_dbu: model.output_level_dbu(),
                }))
            }
        }
    }

    /// Prewarm, remember the result as the settled state, and start from it.
    ///
    /// Ending on `restore_settled` rather than on the prewarm itself makes "a fresh
    /// model" and "a reset model" the same state by construction, write cursors
    /// included.
    fn settle(&mut self) {
        match self {
            Model::Slimmable(s) => s.submodels.iter_mut().for_each(Model::settle),
            // A chain settles as one model: its children rest against each other's
            // output, not each against silence.
            Model::WaveNet(_) | Model::Lstm(_) | Model::Linear(_) | Model::Sequential(_) => {
                self.prewarm();
                self.capture_settled();
                self.restore_settled();
            }
        }
    }

    /// Remember the current state as the settled state. Allocates (construction only).
    pub(crate) fn capture_settled(&mut self) {
        match self {
            Model::WaveNet(w) => w.capture_settled(),
            Model::Lstm(l) => l.capture_settled(),
            // On its own a Linear settles with silence in its history and keeps
            // nothing. Behind another model in a chain it keeps what that model's
            // resting output left there.
            Model::Linear(l) => l.capture_settled(),
            Model::Slimmable(s) => s.submodels.iter_mut().for_each(Model::capture_settled),
            Model::Sequential(s) => s.capture_settled(),
        }
    }

    /// Return to the settled state. Allocation-free.
    pub(crate) fn restore_settled(&mut self) {
        match self {
            Model::WaveNet(w) => w.restore_settled(),
            Model::Lstm(l) => l.restore_settled(),
            Model::Linear(l) => l.restore_settled(),
            Model::Slimmable(s) => s.submodels.iter_mut().for_each(Model::restore_settled),
            Model::Sequential(s) => s.restore_settled(),
        }
    }

    /// Build a model for use as a nested `condition_dsp`, where a WaveNet may emit
    /// more than one output channel (its N rows feed the parent arrays' conditioning).
    /// Only WaveNet has a multi-channel output path; the other architectures are
    /// always mono.
    ///
    /// The nested model is built raw, never prewarmed on its own: it is settled, and
    /// its settled state captured, as part of the WaveNet that owns it.
    ///
    /// A [`Sequential`] is refused here, on its own or inside a container, with
    /// [`Error::UnsupportedFeature`]. The owning WaveNet settles what is nested in
    /// it by running silence for its own prewarm length, and a chain needs its
    /// receptive field on top of that (see "Settling" on [`Sequential`]). NAM Core
    /// is no reference for the shape either: it loads it, and v0.6.0 crashes
    /// running it when a child of the chain is a WaveNet.
    pub(crate) fn from_nam_conditioning(model: &NamModel) -> Result<Self, Error> {
        match &model.config {
            ModelConfig::WaveNet(_) => {
                Ok(Model::WaveNet(Box::new(WaveNet::new_conditioning(model)?)))
            }
            _ if crate::sequential::is_or_contains_sequential(model) => Err(
                Error::UnsupportedFeature("a Sequential as a condition_dsp".into()),
            ),
            _ => Model::build(model),
        }
    }

    /// Process a buffer of mono samples in place. Allocation-free.
    pub fn process_buffer(&mut self, io: &mut [f32]) {
        match self {
            Model::WaveNet(w) => w.process_buffer(io),
            Model::Lstm(l) => l.process_buffer(io),
            Model::Linear(l) => l.process_buffer(io),
            Model::Slimmable(s) => s.submodels[s.active].process_buffer(io),
            Model::Sequential(s) => s.process_buffer(io),
        }
    }

    /// Process a single mono sample. Allocation-free.
    pub fn process_sample(&mut self, x: f32) -> f32 {
        match self {
            Model::WaveNet(w) => w.process_sample(x),
            Model::Lstm(l) => l.process_sample(x),
            Model::Linear(l) => l.process_sample(x),
            Model::Slimmable(s) => s.submodels[s.active].process_sample(x),
            Model::Sequential(s) => s.process_sample(x),
        }
    }

    /// Return the model to the state [`Model::from_nam`] built it in: prewarmed,
    /// settled against silence. Bit for bit, the result is a freshly built model.
    ///
    /// This restores a copy of the settled state that was captured at construction.
    /// It does not push the silence through the model again, so it costs a few copies
    /// rather than a prewarm: no forward pass, no allocation, no locks. It is safe to
    /// call on the audio thread.
    ///
    /// For a [`Slimmable`] container it restores every submodel and leaves the active
    /// selection where it is, so a later [`Slimmable::select`] cannot surface stale
    /// state from a previously active submodel. For a [`Sequential`] it restores
    /// every child of the chain.
    ///
    /// To go back to the zero-filled starting state instead, use
    /// [`Model::reset_without_prewarm`].
    ///
    /// One exception on cost: a `Model` assembled by hand around a raw
    /// [`WaveNet::new`] or [`Lstm::new`] has no captured state, so `reset` has to
    /// clear it and run the prewarm again. That is still allocation-free, but it is a
    /// full forward pass over [`prewarm_samples`](Self::prewarm_samples) samples.
    pub fn reset(&mut self) {
        // Every submodel of a container: iterating a `Vec` allocates nothing.
        self.restore_settled();
    }

    /// Return the model to its zero-filled starting state, **without** prewarming:
    /// the state [`Model::from_nam_without_prewarm`] builds, and what `reset` did up
    /// to and including 0.4.1.
    ///
    /// The samples that follow are a startup transient again, exactly as on a model
    /// built without prewarm. For a [`Slimmable`] container this resets every
    /// submodel and leaves the active selection where it is, and for a
    /// [`Sequential`] it resets every child. Allocation-free, and safe to call on
    /// the audio thread.
    pub fn reset_without_prewarm(&mut self) {
        match self {
            Model::WaveNet(w) => w.reset(),
            Model::Lstm(l) => l.reset(),
            Model::Linear(l) => l.reset(),
            Model::Slimmable(s) => s
                .submodels
                .iter_mut()
                .for_each(Model::reset_without_prewarm),
            Model::Sequential(s) => s.reset_without_prewarm(),
        }
    }

    /// Settle the model against silence, so the samples that follow are not a startup
    /// transient.
    ///
    /// **You rarely need to call this.** [`Model::from_nam`] returns a prewarmed model
    /// and [`Model::reset`] restores that state. It is here for the opt-out path,
    /// after [`Model::from_nam_without_prewarm`] or [`Model::reset_without_prewarm`].
    ///
    /// What it is for: a model that starts from zero-filled history is not at rest.
    /// The network's biases mean that silence does not leave its state at zero, so
    /// until such a model has run for a while its output differs, audibly, from what
    /// the same model produces once it has been running. `prewarm` pushes
    /// [`prewarm_samples`](Self::prewarm_samples) zeros through the model and discards
    /// the output, which is what NAM Core does on `Reset()`.
    ///
    /// `prewarm` does not reset first. It pushes silence from whatever state the
    /// model is in. On a model that is already settled it changes nothing, so a host
    /// that pre-rolls silence itself is unaffected.
    ///
    /// A [`Slimmable`] container prewarms **every** submodel, each with its own
    /// length, not only the active one.
    ///
    /// A [`Sequential`] pushes the silence through its children in series. Its
    /// `prewarm_samples()` is longer than NAM Core's count for the chain, by the
    /// chain's [`receptive_field`](Self::receptive_field): a child further down the
    /// chain is not fed silence but the resting output of the child before it, so
    /// its history has to fill with that as well. NAM Core stops short of that
    /// unless the host's buffer is long enough; see [`Sequential`].
    ///
    /// It allocates nothing, but it is a setup call and not one for the audio thread:
    /// it runs the full forward pass over `prewarm_samples()` samples, which for an
    /// LSTM is half a second of audio.
    pub fn prewarm(&mut self) {
        match self {
            Model::WaveNet(w) => w.prewarm(),
            Model::Lstm(l) => l.prewarm(),
            // Silence leaves a Linear's history as it is: there is nothing to push.
            Model::Linear(_) => {}
            Model::Slimmable(s) => s.submodels.iter_mut().for_each(Model::prewarm),
            Model::Sequential(s) => s.prewarm(),
        }
    }

    /// How many samples of silence it takes to settle the model: what
    /// [`Model::from_nam`] runs once at construction and what
    /// [`prewarm`](Self::prewarm) pushes. A model from
    /// [`Model::from_nam_without_prewarm`] that is then fed this much silence is the
    /// model `from_nam` returns. It is NAM Core's `GetPrewarmSamples()`, but for the
    /// two cases marked:
    ///
    /// - **WaveNet:** its [`receptive_field`](Self::receptive_field). (Not when a
    ///   nested `condition_dsp` settles in more or fewer samples than its own
    ///   receptive field: longer over an LSTM, shorter over a Linear.)
    /// - **LSTM:** half a second at the sample rate the file states, so `24000` at
    ///   48 kHz. A file that states none counts as 48 kHz. NAM Core reports `1` for
    ///   such a file and pushes one buffer of the host's size, so there the two
    ///   differ: see [`Lstm::prewarm_samples`].
    /// - **Linear:** `0`. Silence leaves its zero-filled history as it is, so it is
    ///   settled from the start.
    /// - **[`Slimmable`]:** the active submodel's length. `prewarm` itself settles
    ///   every submodel, each with its own length.
    /// - **[`Sequential`]:** what its children need for their own state, added up,
    ///   plus the chain's [`receptive_field`](Self::receptive_field), so that each
    ///   child's history fills with the resting output of the child before it. NAM
    ///   Core reports the first part alone, which is this less the receptive field,
    ///   and that much silence does not settle a chain: there the two differ, and
    ///   [`Sequential`] says what follows from it.
    ///
    /// Use this, not [`receptive_field`](Self::receptive_field), if you push the
    /// silence yourself: the receptive field of an LSTM is `0`, but it still needs
    /// settling.
    pub fn prewarm_samples(&self) -> usize {
        match self {
            Model::WaveNet(w) => w.prewarm_samples(),
            Model::Lstm(l) => l.prewarm_samples(),
            Model::Linear(l) => l.prewarm_samples(),
            Model::Slimmable(s) => s.submodels[s.active].prewarm_samples(),
            Model::Sequential(s) => s.prewarm_samples(),
        }
    }

    /// How much silence this model's own state takes to settle, as NAM Core counts
    /// it (`GetPrewarmSamples()`): [`prewarm_samples`](Self::prewarm_samples) for
    /// every model but a [`Sequential`], whose `prewarm_samples` also covers its
    /// receptive field. A chain sums this over its children, so that a chain nested
    /// in a chain does not have its receptive field counted twice.
    pub(crate) fn state_prewarm_samples(&self) -> usize {
        match self {
            Model::Sequential(s) => s.state_prewarm_samples(),
            Model::Slimmable(s) => s.submodels[s.active].state_prewarm_samples(),
            Model::WaveNet(_) | Model::Lstm(_) | Model::Linear(_) => self.prewarm_samples(),
        }
    }

    /// The sample rate, in Hz, the model expects its input to be at — falling back
    /// to [`crate::model::DEFAULT_SAMPLE_RATE`] when the file does not specify one.
    ///
    /// **You must feed the model audio at this rate.** `nam-rs` runs the forward pass
    /// at whatever rate you hand it and does *not* resample. A model captured at one
    /// rate fed audio at another produces silently wrong output: its dilations and
    /// recurrence are defined in samples, not seconds. If your host runs at a
    /// different rate, resample to this rate before [`crate::Model::process_buffer`]
    /// and back afterwards — resampling is the caller's responsibility. Mirrors NAM
    /// Core's `GetExpectedSampleRate()`.
    ///
    /// A [`Sequential`] that states no rate of its own reports its children's, as
    /// in NAM Core: the rate of the first child that has one. Its children cannot
    /// disagree, since a chain whose stated rates differ does not load.
    pub fn expected_sample_rate(&self) -> f64 {
        match self {
            Model::WaveNet(w) => w.expected_sample_rate,
            Model::Lstm(l) => l.expected_sample_rate,
            Model::Linear(l) => l.expected_sample_rate,
            Model::Slimmable(s) => s.expected_sample_rate,
            Model::Sequential(s) => s.expected_sample_rate,
        }
    }

    /// Output loudness in dBFS RMS, if the file records it — see
    /// [`crate::Metadata::loudness`], and note it is not LUFS.
    ///
    /// This and the two calibration levels come from the file's own `metadata`
    /// block, as in NAM Core. A [`Slimmable`] container or a [`Sequential`] chain
    /// reports its own, never those of the models nested in it, and `None` when it
    /// has none: the loudness of an amp is not the loudness of that amp through an
    /// impulse response.
    pub fn loudness(&self) -> Option<f32> {
        match self {
            Model::WaveNet(w) => w.loudness,
            Model::Lstm(l) => l.loudness,
            Model::Linear(l) => l.loudness,
            Model::Slimmable(s) => s.loudness,
            Model::Sequential(s) => s.loudness,
        }
    }

    /// Input calibration level in dBu (analog level at 0 dBFS in), if present.
    pub fn input_level_dbu(&self) -> Option<f32> {
        match self {
            Model::WaveNet(w) => w.input_level_dbu,
            Model::Lstm(l) => l.input_level_dbu,
            Model::Linear(l) => l.input_level_dbu,
            Model::Slimmable(s) => s.input_level_dbu,
            Model::Sequential(s) => s.input_level_dbu,
        }
    }

    /// Output calibration level in dBu (analog level at 0 dBFS out), if present.
    pub fn output_level_dbu(&self) -> Option<f32> {
        match self {
            Model::WaveNet(w) => w.output_level_dbu,
            Model::Lstm(l) => l.output_level_dbu,
            Model::Linear(l) => l.output_level_dbu,
            Model::Slimmable(s) => s.output_level_dbu,
            Model::Sequential(s) => s.output_level_dbu,
        }
    }

    /// The model's processing latency in samples.
    ///
    /// For WaveNet this is the receptive field: how many past samples the output
    /// depends on. A host can report it as plugin latency.
    ///
    /// A model from [`Model::from_nam`], or after [`reset`](Self::reset), is already
    /// settled and has no startup transient. On a model that was **not** prewarmed
    /// ([`Model::from_nam_without_prewarm`], [`Model::reset_without_prewarm`]) the
    /// first this-many output samples are that transient, computed against zero
    /// history.
    ///
    /// An LSTM has no receptive field, so this is `0`. That does **not** mean an LSTM
    /// needs no settling: its recurrent state has to settle too, and the length of
    /// that is [`prewarm_samples`](Self::prewarm_samples), not this.
    ///
    /// For a Linear this is the length of its impulse response in taps. It is the
    /// opposite case: a receptive field, and nothing to settle, because its
    /// zero-filled history is already the settled state.
    ///
    /// For a [`Sequential`] it is the receptive field of the chain as one filter.
    /// Each child reaches one sample less far back than its own receptive field,
    /// which counts the current sample, and those reaches add up: a WaveNet of
    /// 4093 followed by a Linear of 6000 taps gives `4092 + 5999 + 1 = 10092`. An
    /// LSTM child has no receptive field and adds nothing, and a chain of nothing
    /// but LSTMs reports `0`.
    pub fn receptive_field(&self) -> usize {
        match self {
            Model::WaveNet(w) => w.receptive_field(),
            Model::Lstm(_) => 0,
            Model::Linear(l) => l.receptive_field(),
            Model::Slimmable(s) => s.submodels[s.active].receptive_field(),
            Model::Sequential(s) => s.receptive_field(),
        }
    }

    /// Number of output channels this model emits, matching NAM Core. WaveNet defers to
    /// its post-stack head / last layer-array; LSTM, Linear and Sequential are always
    /// mono. Used when this model is a nested `condition_dsp` whose rows become the
    /// parent's N-wide conditioning.
    pub(crate) fn num_output_channels(&self) -> usize {
        match self {
            Model::WaveNet(w) => w.num_output_channels(),
            // A chain's children are built mono, the last one included.
            Model::Lstm(_) | Model::Linear(_) | Model::Sequential(_) => 1,
            Model::Slimmable(s) => s.submodels[s.active].num_output_channels(),
        }
    }

    /// Run a mono `input[..n]` chunk, writing `num_output_channels() × n` planar
    /// `[ch][t]` into `out`. Allocation-free; used to produce a nested `condition_dsp`'s
    /// multi-channel conditioning for the parent WaveNet.
    pub(crate) fn process_block_multi(&mut self, input: &[f32], out: &mut [f32], n: usize) {
        match self {
            Model::WaveNet(w) => w.process_block_multi(input, out, n),
            Model::Lstm(l) => {
                // LSTM is always mono-out: copy the input into `out` and run in place.
                out[..n].copy_from_slice(&input[..n]);
                l.process_buffer(&mut out[..n]);
            }
            Model::Linear(l) => {
                // So is a Linear here: only the one-in, one-out shape is built.
                out[..n].copy_from_slice(&input[..n]);
                l.process_buffer(&mut out[..n]);
            }
            Model::Slimmable(s) => s.submodels[s.active].process_block_multi(input, out, n),
            Model::Sequential(s) => {
                // Mono, like the two above. (Not reached today: a Sequential is
                // refused as a `condition_dsp`.)
                out[..n].copy_from_slice(&input[..n]);
                s.process_buffer(&mut out[..n]);
            }
        }
    }

    /// The width-selectable container, if this model is one. Use it to drive the
    /// slim dial ([`Slimmable::select`] / [`Slimmable::set_slim_size`]); every other
    /// model returns `None`. That includes a [`Sequential`] with a container among
    /// its children: that child runs its last submodel, the full one, and NAM
    /// Core's Sequential does not pass the dial on to its children either.
    pub fn as_slimmable(&self) -> Option<&Slimmable> {
        match self {
            Model::Slimmable(s) => Some(s),
            _ => None,
        }
    }

    /// Mutable variant of [`Model::as_slimmable`], for setting the active submodel.
    pub fn as_slimmable_mut(&mut self) -> Option<&mut Slimmable> {
        match self {
            Model::Slimmable(s) => Some(s),
            _ => None,
        }
    }
}

// Compile-time guarantee that the runtime types stay `Send + Sync`: a real-time
// consumer builds the model off the audio thread and moves it onto the audio thread.
// If a future field drops either auto-trait (e.g. an `Rc` or `Cell` creeps in), this
// fails to compile instead of breaking downstream code.
const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    let _ = assert_send_sync::<Model>;
    let _ = assert_send_sync::<WaveNet>;
    let _ = assert_send_sync::<Lstm>;
    let _ = assert_send_sync::<Linear>;
    let _ = assert_send_sync::<Slimmable>;
    let _ = assert_send_sync::<Sequential>;
};

/// Refuse a container NAM Core's `ContainerModel` constructor refuses, with
/// [`Error::UnsupportedFeature`]:
///
/// - **`max_value`s out of order.** They must ascend strictly. The dial picks the
///   first submodel whose `max_value` exceeds it, so out of order (or repeated) a
///   submodel can never be picked.
/// - **A last `max_value` below 1.0.** The dial runs to 1.0, and the last submodel
///   is the full one.
/// - **A submodel at another sample rate.** Every submodel runs on the same audio.
///   A rate a file does not state is unknown and matches anything, on either side,
///   as in NAM Core. (A WaveNet's `condition_dsp` is held to a stricter rule, where
///   unknown matches only unknown: that check is in [`WaveNet::new`].) A Sequential
///   submodel that states none presents the rate of its children, as it does there.
fn check_container(model: &NamModel, cfg: &SlimmableConfig) -> Result<(), Error> {
    for (i, pair) in cfg.submodels.windows(2).enumerate() {
        if pair[1].max_value <= pair[0].max_value {
            return Err(Error::UnsupportedFeature(format!(
                "SlimmableContainer submodels must be in ascending max_value order \
                 (submodel {} has {}, after {})",
                i + 1,
                pair[1].max_value,
                pair[0].max_value
            )));
        }
    }
    if let Some(last) = cfg.submodels.last() {
        if last.max_value < 1.0 {
            return Err(Error::UnsupportedFeature(format!(
                "the last SlimmableContainer submodel must have max_value >= 1.0 (it has {})",
                last.max_value
            )));
        }
    }
    if let Some(rate) = model.known_sample_rate() {
        for (i, sm) in cfg.submodels.iter().enumerate() {
            if sm
                .model
                .resolved_sample_rate()
                .is_some_and(|sub| sub != rate)
            {
                return Err(Error::UnsupportedFeature(format!(
                    "SlimmableContainer submodel {i} has a different sample rate from \
                     the container ({rate} Hz)"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_WAVENET: &str = r#"{
        "version": "0.5.4", "architecture": "WaveNet",
        "config": { "layers": [{
            "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
            "kernel_size": 1, "dilations": [1], "activation": "ReLU",
            "gated": false, "head_bias": false
        }], "head": null, "head_scale": 10.0 },
        "weights": [1.0, 2.0, 0.5, 1.0, 3.0, 0.1, 0.5, 10.0]
    }"#;

    const TINY_LSTM: &str = r#"{
        "version": "0.5.4", "architecture": "LSTM",
        "config": { "input_size": 1, "hidden_size": 1, "num_layers": 1 },
        "weights": [1.0,0.0, 0.0,0.0, 2.0,0.0, 0.0,0.0, 0.0,0.0,0.0,0.0, 0.0, 0.0, 3.0, 0.5]
    }"#;

    const TINY_LSTM_WITH_METADATA: &str = r#"{
        "version": "0.5.4", "architecture": "LSTM",
        "sample_rate": 44100,
        "metadata": {"loudness": -20.02, "input_level_dbu": 18.3, "output_level_dbu": 12.3},
        "config": { "input_size": 1, "hidden_size": 1, "num_layers": 1 },
        "weights": [1.0,0.0, 0.0,0.0, 2.0,0.0, 0.0,0.0, 0.0,0.0,0.0,0.0, 0.0, 0.0, 3.0, 0.5]
    }"#;

    const TINY_SLIMMABLE_WITH_OWN_METADATA: &str = r#"{
        "version": "0.7.0", "architecture": "SlimmableContainer",
        "sample_rate": 44100,
        "metadata": {"loudness": -1.0, "input_level_dbu": 2.0, "output_level_dbu": 3.0},
        "config": { "submodels": [
            { "max_value": 1.0, "model": {
                "version": "0.5.4", "architecture": "LSTM",
                "metadata": {"loudness": -99.0, "input_level_dbu": 98.0, "output_level_dbu": 97.0},
                "config": { "input_size": 1, "hidden_size": 1, "num_layers": 1 },
                "weights": [1.0,0.0, 0.0,0.0, 2.0,0.0, 0.0,0.0, 0.0,0.0,0.0,0.0, 0.0, 0.0, 3.0, 0.5]
            }}
        ]},
        "weights": []
    }"#;

    #[test]
    fn from_nam_builds_wavenet() {
        let m = NamModel::from_json_str(TINY_WAVENET).unwrap();
        let mut model = Model::from_nam(&m).unwrap();
        assert!(matches!(model, Model::WaveNet(_)));
        let mut buf = [0.5_f32];
        model.process_buffer(&mut buf);
        assert!((buf[0] - 10.0).abs() < 1e-5, "got {}", buf[0]);
    }

    #[test]
    fn receptive_field_zero_for_lstm_warmup_for_wavenet() {
        // TINY_WAVENET: kernel 1, dilation 1 -> rf = 1. LSTM has no receptive field -> 0.
        let wn = Model::from_nam(&NamModel::from_json_str(TINY_WAVENET).unwrap()).unwrap();
        assert_eq!(wn.receptive_field(), 1);
        let lstm = Model::from_nam(&NamModel::from_json_str(TINY_LSTM).unwrap()).unwrap();
        assert_eq!(lstm.receptive_field(), 0);
    }

    // Four taps and a bias, at 44.1 kHz, with calibration metadata.
    const TINY_LINEAR: &str = r#"{
        "version": "0.5.4", "architecture": "Linear",
        "sample_rate": 44100,
        "metadata": {"loudness": -20.02, "input_level_dbu": 18.3, "output_level_dbu": 12.3},
        "config": { "receptive_field": 4, "bias": true },
        "weights": [1.0, 2.0, 3.0, 4.0, 0.5]
    }"#;

    #[test]
    fn from_nam_builds_linear() {
        let nam = NamModel::from_json_str(TINY_LINEAR).unwrap();
        let mut model = Model::from_nam(&nam).unwrap();
        assert!(matches!(model, Model::Linear(_)));
        assert!(model.as_slimmable().is_none());

        // The receptive field is the length of the response, and there is nothing to
        // prewarm.
        assert_eq!(model.receptive_field(), 4);
        assert_eq!(model.prewarm_samples(), 0);
        assert_eq!(model.expected_sample_rate(), 44_100.0);
        assert_eq!(model.loudness(), Some(-20.02));
        assert_eq!(model.input_level_dbu(), Some(18.3));
        assert_eq!(model.output_level_dbu(), Some(12.3));

        // A unit impulse comes out as the taps in file order, on top of the bias.
        let mut buf = [1.0_f32, 0.0, 0.0, 0.0, 0.0];
        model.process_buffer(&mut buf);
        assert_eq!(buf, [1.5, 2.5, 3.5, 4.5, 0.5]);

        // Both resets clear the history, and the per-sample path agrees.
        model.process_buffer(&mut [0.3, -0.7]);
        model.reset();
        assert_eq!(model.process_sample(1.0), 1.5);
        assert_eq!(model.process_sample(0.0), 2.5);
        model.reset_without_prewarm();
        model.prewarm();
        assert_eq!(model.process_sample(1.0), 1.5);
    }

    #[test]
    fn prewarm_samples_is_receptive_field_for_wavenet_and_half_a_second_for_lstm() {
        let wn = Model::from_nam(&NamModel::from_json_str(TINY_WAVENET).unwrap()).unwrap();
        assert_eq!(wn.prewarm_samples(), wn.receptive_field());

        // An LSTM's receptive field is 0, but its prewarm length is not. No
        // `sample_rate` in the file -> the 48 kHz default -> 24000.
        let lstm = Model::from_nam(&NamModel::from_json_str(TINY_LSTM).unwrap()).unwrap();
        assert_eq!(lstm.receptive_field(), 0);
        assert_eq!(lstm.prewarm_samples(), 24_000);

        // 44.1 kHz -> 22050.
        let lstm =
            Model::from_nam(&NamModel::from_json_str(TINY_LSTM_WITH_METADATA).unwrap()).unwrap();
        assert_eq!(lstm.prewarm_samples(), 22_050);
    }

    #[test]
    fn slimmable_prewarm_samples_follow_the_active_submodel() {
        // slimmable_container.nam: an LSTM, then two WaveNets. Each submodel reports
        // its own length; the counts themselves are pinned against NAM Core in
        // tests/prewarm.rs.
        let mut model = container();
        let mut seen = Vec::new();
        for i in 0..3 {
            model.as_slimmable_mut().unwrap().select(i);
            let s = model.as_slimmable().unwrap();
            assert_eq!(
                model.prewarm_samples(),
                s.submodels[i].prewarm_samples(),
                "submodel {i}"
            );
            seen.push(model.prewarm_samples());
        }
        assert_eq!(seen[0], 24_000, "LSTM submodel at 48 kHz");
        assert!(seen[1] != seen[2], "the two WaveNets differ in depth");
    }

    fn reference_nam() -> NamModel {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference.nam");
        NamModel::from_json_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn run64(m: &mut Model) -> Vec<f32> {
        let mut buf = vec![0.25_f32; 64];
        m.process_buffer(&mut buf);
        buf
    }

    #[test]
    fn from_nam_and_reset_yield_the_settled_state() {
        // The settled state is "the zero-filled state, then prewarm": derive it from
        // the opt-out constructor plus an explicit prewarm, and require `from_nam`
        // and `reset` to land on exactly that.
        let nam = reference_nam();
        let mut by_hand = Model::from_nam_without_prewarm(&nam).unwrap();
        by_hand.prewarm();
        let settled = run64(&mut by_hand);

        let mut model = Model::from_nam(&nam).unwrap();
        assert_eq!(run64(&mut model), settled, "from_nam must prewarm");

        model.reset();
        assert_eq!(
            run64(&mut model),
            settled,
            "reset must restore the settled state"
        );
    }

    #[test]
    fn without_prewarm_paths_yield_the_zero_filled_state() {
        // The zero-filled state is what the raw constructor starts from, which is
        // what `from_nam` wrapped before it prewarmed.
        let nam = reference_nam();
        let mut zero = vec![0.25_f32; 64];
        WaveNet::new(&nam).unwrap().process_buffer(&mut zero);

        let mut cold = Model::from_nam_without_prewarm(&nam).unwrap();
        assert_eq!(
            run64(&mut cold),
            zero,
            "from_nam_without_prewarm must not prewarm"
        );
        cold.reset_without_prewarm();
        assert_eq!(
            run64(&mut cold),
            zero,
            "reset_without_prewarm must not prewarm"
        );

        // The two starting states differ, so the tests above are not vacuous.
        assert_ne!(run64(&mut Model::from_nam(&nam).unwrap()), zero);

        // Either reset works on a model from either constructor.
        let mut model = Model::from_nam(&nam).unwrap();
        model.reset_without_prewarm();
        assert_eq!(run64(&mut model), zero);
        cold.reset();
        assert_eq!(run64(&mut cold), run64(&mut Model::from_nam(&nam).unwrap()));
    }

    #[test]
    fn reset_settles_a_model_assembled_around_a_raw_constructor() {
        // `Model`'s variants are public, so a caller can wrap a raw `WaveNet::new` or
        // `Lstm::new` without going through `from_nam`. Such a model has no captured
        // settled state; `reset` must still end up settled, not silently do nothing.
        let nam = reference_nam();
        let settled = run64(&mut Model::from_nam(&nam).unwrap());
        let mut wrapped = Model::WaveNet(Box::new(WaveNet::new(&nam).unwrap()));
        run64(&mut wrapped);
        wrapped.reset();
        assert_eq!(run64(&mut wrapped), settled);

        let lstm = NamModel::from_json_str(TINY_LSTM).unwrap();
        let settled = run64(&mut Model::from_nam(&lstm).unwrap());
        let mut wrapped = Model::Lstm(Lstm::new(&lstm).unwrap());
        run64(&mut wrapped);
        wrapped.reset();
        assert_eq!(run64(&mut wrapped), settled);
    }

    #[test]
    fn from_nam_builds_lstm() {
        let m = NamModel::from_json_str(TINY_LSTM).unwrap();
        assert!(matches!(Model::from_nam(&m).unwrap(), Model::Lstm(_)));
        // The hand-derived number below is the first step from the file's initial
        // state, so it needs the model un-prewarmed.
        let mut model = Model::from_nam_without_prewarm(&m).unwrap();
        assert!(matches!(model, Model::Lstm(_)));
        let mut buf = [0.5_f32];
        model.process_buffer(&mut buf);
        assert!((buf[0] - 1.1623).abs() < 1e-3, "got {}", buf[0]);
    }

    #[test]
    fn model_calibration_accessors_default_to_none_when_file_omits_metadata() {
        // TINY_WAVENET / TINY_LSTM have no `metadata` block and no `sample_rate`.
        let wn = Model::from_nam(&NamModel::from_json_str(TINY_WAVENET).unwrap()).unwrap();
        assert_eq!(wn.loudness(), None);
        assert_eq!(wn.input_level_dbu(), None);
        assert_eq!(wn.output_level_dbu(), None);
        assert_eq!(wn.expected_sample_rate(), crate::model::DEFAULT_SAMPLE_RATE);

        let lstm = Model::from_nam(&NamModel::from_json_str(TINY_LSTM).unwrap()).unwrap();
        assert_eq!(lstm.loudness(), None);
        assert_eq!(lstm.input_level_dbu(), None);
        assert_eq!(lstm.output_level_dbu(), None);
        assert_eq!(
            lstm.expected_sample_rate(),
            crate::model::DEFAULT_SAMPLE_RATE
        );
    }

    #[test]
    fn model_calibration_accessors_match_nam_model() {
        let m = NamModel::from_json_str(TINY_LSTM_WITH_METADATA).unwrap();
        let model = Model::from_nam(&m).unwrap();

        // Model must agree with the NamModel it was built from...
        assert_eq!(model.expected_sample_rate(), m.expected_sample_rate());
        assert_eq!(model.loudness(), m.loudness());
        assert_eq!(model.input_level_dbu(), m.input_level_dbu());
        assert_eq!(model.output_level_dbu(), m.output_level_dbu());

        // ...and those values must actually be the non-default ones from the file,
        // not coincidentally-matching defaults.
        assert_eq!(model.expected_sample_rate(), 44100.0);
        assert_eq!(model.loudness(), Some(-20.02));
        assert_eq!(model.input_level_dbu(), Some(18.3));
        assert_eq!(model.output_level_dbu(), Some(12.3));
    }

    fn container() -> Model {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/slimmable_container.nam");
        let json = std::fs::read_to_string(path).expect("read container");
        let m = NamModel::from_json_str(&json).expect("parse container");
        Model::from_nam(&m).expect("build container")
    }

    #[test]
    fn from_nam_builds_slimmable_default_full() {
        let mut model = container();
        let s = model.as_slimmable_mut().expect("is slimmable");
        assert_eq!(s.len(), 3);
        assert_eq!(s.active_index(), 2, "default = last/full submodel");
    }

    #[test]
    fn slimmable_calibration_is_the_containers_own_not_the_active_submodels() {
        // tests/fixtures/slimmable_container.nam has no top-level `metadata` block of
        // its own, but its 3 submodels each carry a distinct, non-null `loudness`
        // (-37.84, -20.02, -25.51). If `Model::loudness()` ever again delegated to the
        // active submodel instead of the container's own metadata, this would return
        // `Some(..)` and change as `select()` moves between submodels; it must stay
        // `None` throughout regardless of which submodel is active.
        let mut model = container();
        for i in 0..3 {
            model.as_slimmable_mut().unwrap().select(i);
            assert_eq!(
                model.loudness(),
                None,
                "submodel {i} leaked its own loudness"
            );
            assert_eq!(
                model.input_level_dbu(),
                None,
                "submodel {i} leaked its own input_level_dbu"
            );
            assert_eq!(
                model.output_level_dbu(),
                None,
                "submodel {i} leaked its own output_level_dbu"
            );
        }
    }

    #[test]
    fn slimmable_calibration_reads_the_containers_own_metadata_not_the_submodels() {
        let m = NamModel::from_json_str(TINY_SLIMMABLE_WITH_OWN_METADATA).unwrap();
        let model = Model::from_nam(&m).unwrap();
        assert_eq!(
            model.expected_sample_rate(),
            44100.0,
            "must be the container's sample_rate, not the 48 kHz default of the submodel, which states none"
        );
        assert_eq!(
            model.loudness(),
            Some(-1.0),
            "must be the container's loudness, not the submodel's -99.0"
        );
        assert_eq!(model.input_level_dbu(), Some(2.0));
        assert_eq!(model.output_level_dbu(), Some(3.0));
    }

    #[test]
    fn select_clamps_out_of_range() {
        let mut model = container();
        let s = model.as_slimmable_mut().unwrap();
        s.select(0);
        assert_eq!(s.active_index(), 0);
        s.select(99);
        assert_eq!(s.active_index(), 2, "clamped to last");
    }

    #[test]
    fn set_slim_size_picks_first_threshold_above_value() {
        let mut model = container();
        let s = model.as_slimmable_mut().unwrap();
        // max_values = [0.33, 0.66, 1.0]; first max_value > v, else last.
        s.set_slim_size(0.0);
        assert_eq!(s.active_index(), 0); // 0.33 > 0.0
        s.set_slim_size(0.5);
        assert_eq!(s.active_index(), 1); // 0.33 !> 0.5, 0.66 > 0.5
        s.set_slim_size(0.99);
        assert_eq!(s.active_index(), 2); // only 1.0 > 0.99
        s.set_slim_size(5.0);
        assert_eq!(s.active_index(), 2); // none > 5.0 -> last
    }

    #[test]
    fn size_breakpoints_are_every_threshold_but_the_last() {
        // The fixture's max_values are [0.33, 0.66, 1.0]. NAM Core's
        // `GetSlimmableSizeBreakpoints()` drops the final one (its loop is
        // `i + 1 < size()`): the last submodel is the catch-all, so its threshold is
        // not a boundary a dial can cross.
        let model = container();
        let s = model.as_slimmable().unwrap();
        assert_eq!(s.size_breakpoints(), &[0.33, 0.66]);
        assert_eq!(s.size_breakpoints().len(), s.len() - 1);
    }

    #[test]
    fn size_breakpoints_are_empty_for_a_single_submodel() {
        let m = NamModel::from_json_str(TINY_SLIMMABLE_WITH_OWN_METADATA).unwrap();
        let model = Model::from_nam(&m).unwrap();
        let s = model.as_slimmable().unwrap();
        assert_eq!(s.len(), 1);
        assert!(s.size_breakpoints().is_empty());
    }

    #[test]
    fn size_breakpoints_are_where_set_slim_size_changes_submodel() {
        // The point of the accessor: a host snaps its dial to these values. Each one
        // is the first value that selects the next submodel up (`max_value > value`
        // is strict), and anything below it still selects the one before.
        let mut model = container();
        let breakpoints = model.as_slimmable().unwrap().size_breakpoints().to_vec();
        let s = model.as_slimmable_mut().unwrap();
        for (i, &b) in breakpoints.iter().enumerate() {
            s.set_slim_size(b);
            assert_eq!(s.active_index(), i + 1, "at breakpoint {b}");
            s.set_slim_size(b - 1e-3);
            assert_eq!(s.active_index(), i, "just below breakpoint {b}");
        }
    }

    #[test]
    fn reset_clears_all_submodels_not_just_active() {
        // reset() must restore EVERY submodel to initial conditions, not only the
        // active one — Model::reset's contract is a full clean slate. The LSTM
        // submodel (index 0, receptive field 1) is ideal: state shows up immediately.
        let mut model = container();

        // Probe value a fresh (never-processed) submodel-0 produces.
        let mut fresh = container();
        fresh.as_slimmable_mut().unwrap().select(0);
        let mut probe_fresh = vec![0.3_f32; 8];
        fresh.process_buffer(&mut probe_fresh);

        // Dirty submodel 0, switch away, reset, switch back: it must be clean again.
        model.as_slimmable_mut().unwrap().select(0);
        let mut warm = vec![0.5_f32; 16];
        model.process_buffer(&mut warm);
        model.as_slimmable_mut().unwrap().select(2);
        model.reset();
        model.as_slimmable_mut().unwrap().select(0);
        let mut probe = vec![0.3_f32; 8];
        model.process_buffer(&mut probe);

        for (i, (got, want)) in probe.iter().zip(&probe_fresh).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "reset left submodel 0 dirty at sample {i}: {got} vs fresh {want}"
            );
        }
    }

    /// A deterministic, non-constant signal to leave a submodel's state well away
    /// from the settled one.
    fn busy_signal(n: usize) -> Vec<f32> {
        (0..n).map(|i| 0.6 * (i as f32 * 0.37).sin()).collect()
    }

    /// Select submodel `i` with plain [`Slimmable::select`], push `input` through it,
    /// and return the output.
    fn run_on(model: &mut Model, i: usize, input: &[f32]) -> Vec<f32> {
        model.as_slimmable_mut().unwrap().select(i);
        let mut io = input.to_vec();
        model.process_buffer(&mut io);
        io
    }

    #[test]
    fn select_and_reset_starts_the_incoming_submodel_from_the_settled_state() {
        // Switch away and back. With plain `select` the submodel resumes from the
        // state it was left in; with `select_and_reset` it must start exactly where
        // a freshly built (prewarmed) container starts it, as NAM Core's
        // `SetSlimmableSize` does by resetting the incoming submodel.
        let probe = vec![0.3_f32; 64];
        for i in 0..3 {
            let away = (i + 1) % 3;
            let want = run_on(&mut container(), i, &probe);

            // Control: the same journey with plain `select` does not land there, so
            // the assertion below is not vacuous.
            let mut resumed = container();
            run_on(&mut resumed, i, &busy_signal(256));
            resumed.as_slimmable_mut().unwrap().select(away);
            assert_ne!(
                run_on(&mut resumed, i, &probe),
                want,
                "submodel {i}: plain select is expected to resume stale state"
            );

            let mut model = container();
            run_on(&mut model, i, &busy_signal(256));
            let s = model.as_slimmable_mut().unwrap();
            s.select(away);
            s.select_and_reset(i);
            assert_eq!(s.active_index(), i);
            let mut got = probe.clone();
            model.process_buffer(&mut got);
            assert_eq!(got, want, "submodel {i} did not start from reset state");
        }
    }

    #[test]
    fn select_and_reset_touches_only_the_incoming_submodel() {
        // NAM Core resets the submodel being switched to and nothing else. Two
        // containers take the same journey, one switching 0 -> 2 with
        // `select_and_reset`, the other with `select`; the submodels that were not
        // switched to must be in the same (dirty) state in both afterwards.
        let probe = vec![0.3_f32; 64];
        let mut plain = container();
        let mut opt_in = container();
        for m in [&mut plain, &mut opt_in] {
            run_on(m, 1, &busy_signal(256));
            run_on(m, 0, &busy_signal(256));
        }
        plain.as_slimmable_mut().unwrap().select(2);
        opt_in.as_slimmable_mut().unwrap().select_and_reset(2);
        for i in [0, 1] {
            assert_eq!(
                run_on(&mut opt_in, i, &probe),
                run_on(&mut plain, i, &probe),
                "submodel {i} was not the incoming one and must be left alone"
            );
        }
    }

    #[test]
    fn select_and_reset_on_the_active_submodel_changes_nothing() {
        // NAM Core's `SetSlimmableSize` returns early when the submodel does not
        // change, so the audio in flight is not interrupted. Same here, including
        // when an out-of-range index clamps onto the submodel that is already active.
        let probe = vec![0.3_f32; 64];
        for (active, index) in [(0, 0), (1, 1), (2, 2), (2, 99)] {
            let mut untouched = container();
            run_on(&mut untouched, active, &busy_signal(256));
            let want = run_on(&mut untouched, active, &probe);

            let mut model = container();
            run_on(&mut model, active, &busy_signal(256));
            let s = model.as_slimmable_mut().unwrap();
            s.select_and_reset(index);
            assert_eq!(s.active_index(), active);
            let mut got = probe.clone();
            model.process_buffer(&mut got);
            assert_eq!(got, want, "active {active}, index {index}: state was reset");
        }
    }

    #[test]
    fn select_and_reset_clamps_out_of_range_and_resets_what_it_lands_on() {
        let probe = vec![0.3_f32; 64];
        let want = run_on(&mut container(), 2, &probe);

        let mut model = container();
        run_on(&mut model, 2, &busy_signal(256));
        let s = model.as_slimmable_mut().unwrap();
        s.select(0);
        s.select_and_reset(99);
        assert_eq!(s.active_index(), 2, "clamped to last");
        let mut got = probe.clone();
        model.process_buffer(&mut got);
        assert_eq!(
            got, want,
            "the clamped-to submodel must start from reset state"
        );
    }

    #[test]
    fn select_and_reset_gives_the_settled_state_on_a_container_built_without_prewarm() {
        // The incoming submodel gets `Model::reset`, which is the settled state on
        // either constructor: `from_nam_without_prewarm` still captures it.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/slimmable_container.nam");
        let nam = NamModel::from_json_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let probe = vec![0.3_f32; 64];
        for i in 0..3 {
            let want = run_on(&mut container(), i, &probe);
            let mut cold = Model::from_nam_without_prewarm(&nam).unwrap();
            let s = cold.as_slimmable_mut().unwrap();
            // Come from another submodel, so `i` is the incoming one even when it is
            // the submodel a fresh container has active (a switch to that is a no-op).
            s.select((i + 1) % 3);
            s.select_and_reset(i);
            let mut got = probe.clone();
            cold.process_buffer(&mut got);
            assert_eq!(got, want, "submodel {i}");
        }
    }

    #[test]
    fn select_and_reset_leaves_a_container_built_without_prewarm_mixed() {
        // The documented consequence of the two rules above on such a container: a
        // submodel that is switched to is settled, and the one that was active from
        // the start is never the incoming one, so it stays zero-filled.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/slimmable_container.nam");
        let nam = NamModel::from_json_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let probe = vec![0.3_f32; 64];
        let fresh_cold = || Model::from_nam_without_prewarm(&nam).unwrap();
        let start = fresh_cold().as_slimmable().unwrap().active_index();
        let zero_filled = run_on(&mut fresh_cold(), start, &probe);
        let settled = run_on(&mut container(), start, &probe);
        assert_ne!(
            zero_filled, settled,
            "the two starts must differ to tell apart"
        );

        let mut cold = fresh_cold();
        cold.as_slimmable_mut().unwrap().select_and_reset(start);
        let mut got = probe.clone();
        cold.process_buffer(&mut got);
        assert_eq!(got, zero_filled, "the starting submodel is left as it was");

        // `Model::reset` is the way out: it settles every submodel, this one included.
        let mut cold = fresh_cold();
        cold.reset();
        assert_eq!(run_on(&mut cold, start, &probe), settled);
    }

    #[test]
    fn set_slim_size_and_reset_picks_the_same_submodel_as_set_slim_size() {
        let mut plain = container();
        let mut opt_in = container();
        for v in [0.0, 0.32, 0.33, 0.5, 0.66, 0.99, 1.0, 5.0, -1.0, f32::NAN] {
            plain.as_slimmable_mut().unwrap().set_slim_size(v);
            opt_in
                .as_slimmable_mut()
                .unwrap()
                .set_slim_size_and_reset(v);
            assert_eq!(
                opt_in.as_slimmable().unwrap().active_index(),
                plain.as_slimmable().unwrap().active_index(),
                "dial value {v}"
            );
        }
    }

    #[test]
    fn set_slim_size_and_reset_resets_the_submodel_it_crosses_into() {
        // The dial-flavoured switch-away-and-back: 0.5 is submodel 1, 0.9 submodel 2.
        let probe = vec![0.3_f32; 64];
        let want = run_on(&mut container(), 1, &probe);

        let mut model = container();
        run_on(&mut model, 1, &busy_signal(256));
        let s = model.as_slimmable_mut().unwrap();
        s.set_slim_size(0.9);
        s.set_slim_size_and_reset(0.5);
        assert_eq!(s.active_index(), 1);
        let mut got = probe.clone();
        model.process_buffer(&mut got);
        assert_eq!(got, want, "submodel 1 did not start from reset state");
    }

    #[test]
    fn set_slim_size_and_reset_within_one_submodel_changes_nothing() {
        // Riding the dial without crossing a breakpoint must not disturb the audio
        // in flight: 0.4 and 0.6 are both submodel 1.
        let probe = vec![0.3_f32; 64];
        let mut untouched = container();
        run_on(&mut untouched, 1, &busy_signal(256));
        let want = run_on(&mut untouched, 1, &probe);

        let mut model = container();
        model.as_slimmable_mut().unwrap().set_slim_size(0.4);
        let mut busy = busy_signal(256);
        model.process_buffer(&mut busy);
        let s = model.as_slimmable_mut().unwrap();
        s.set_slim_size_and_reset(0.6);
        assert_eq!(s.active_index(), 1);
        let mut got = probe.clone();
        model.process_buffer(&mut got);
        assert_eq!(got, want, "moving the dial inside a submodel reset it");
    }

    #[test]
    fn slimmable_processes_through_active_submodel() {
        let mut model = container();
        model.as_slimmable_mut().unwrap().select(0); // LSTM submodel
        let mut a = vec![0.1_f32; 32];
        model.process_buffer(&mut a);
        model.as_slimmable_mut().unwrap().select(2); // full WaveNet submodel
        let mut b = vec![0.1_f32; 32];
        model.process_buffer(&mut b);
    }

    #[test]
    fn as_slimmable_none_for_plain_models() {
        let mut wn = Model::from_nam(&NamModel::from_json_str(TINY_WAVENET).unwrap()).unwrap();
        assert!(wn.as_slimmable_mut().is_none());
    }
}
