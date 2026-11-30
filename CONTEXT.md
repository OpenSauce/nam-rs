# nam-rs

The vocabulary of NAM inference as this crate exposes it. Where NAM's own sources disagree
with each other — the Python trainer, NAM Core, and the TONE3000 catalogue all name things
slightly differently — this file records which sense wins here.

## The file and the model

**`.nam` file**:
The exported artefact: an architecture name, a configuration, and one flat array of weights.
Inert on its own. Parsed into `NamModel`, which is still the file and not yet a Model.
_Avoid_: Model file, profile, capture file

**Model**:
The loaded, stateful thing that turns input samples into output samples. Constructed from a
parsed file, allocates once, then runs on the audio thread. The type is `Model`. In
prose, "model" means this and the thing on disk is a "`.nam` file".
_Avoid_: Runtime, inference object

**Architecture**:
Which network the file declares — WaveNet, LSTM, Linear, SlimmableContainer, or
Sequential. Chosen by the trainer, read from the file, never selected by the caller.

**A1, A2**:
NAM's first and second generation of trained network. A1 is the original WaveNet; an A2
file is either a single WaveNet using the newer feature set or a SlimmableContainer. A
generation label, not an Architecture.

**Submodel**:
One complete, standalone model inside a SlimmableContainer. A container's submodels may
mix architectures. A submodel is a whole model, not a layer or a slice of one.
_Avoid_: Variant, sub-network, branch

**Child**:
One complete, standalone model in a Sequential, which runs its children in series: each
takes the output of the one before it. A whole model, like a Submodel, but every child
runs, where a container runs one submodel at a time.
_Avoid_: Submodel (for a Sequential's), stage, link

**Slim size**:
The width dial on a SlimmableContainer — which submodel is active, as a CPU/quality
trade-off. The values at which the active submodel changes are its breakpoints.
_Avoid_: Quality, level, tier

**Breakpoint**:
A slim size at which the active submodel changes. A container of _n_ submodels has _n_ − 1.

**Layer array**:
A run of dilated WaveNet layers sharing one channel count and kernel size. A WaveNet is one
or more layer arrays in series.

**Head**:
Overloaded in NAM, so always qualified. A _per-array head_ projects the output a layer
array has accumulated from its layers. A _post-stack head_ is an optional chain of
convolutions after the last layer array. `head_scale` is the output gain, not a head.

## Correctness

**Parity**:
Numeric agreement with the reference implementations for the same file and input, from the
first sample: a bound on the error-to-signal ratio and a bound on any one sample. The two
bounds are constants in `tests/common/mod.rs`, which the crate doc's design contract
restates for users. For a Sequential the reference is the Settled chain: the Python
trainer, and NAM Core reset with a buffer long enough to settle it, which a host's buffer
need not be.
Unqualified "parity" always means this.

**Feature coverage**:
How much of NAM Core's feature surface this crate implements. Distinct from Parity — a
model can be numerically exact on the features it does support while lacking others
entirely. Use this term for gap-against-NAM-Core work, never "parity".
_Avoid_: Feature parity

**NAM Core**:
NeuralAmpModelerCore, the canonical C++ inference library. Two words in prose.
_Avoid_: NAMCore, outside identifiers and file names

**Oracle**:
A reference implementation run to produce known-good output for a given file and input —
canonical Python NAM, or the vendored NAM Core. Where the two disagree, Python NAM wins.
Expected values are never hand-authored.

**Fixture**:
A committed test case: a `.nam` file, an input, and an oracle's output for it. Fixtures are
synthetic or taken from NAM Core's MIT-licensed examples.

**Capture**:
A `.nam` file trained from real gear. Captures carry their author's licence, so the ones
the measurements use stay local and uncommitted.

## Signal

**Receptive field**:
How many past samples the output depends on. A WaveNet's follows from its dilations and
kernel sizes; an LSTM's is `0`; a Linear's is the length of its impulse response; a
Sequential's is that of its children as one filter, their reaches added up.

**Warmup**:
The startup transient while a model's state fills from nothing. A property of the model's
history, not of the audio.

**Settled**:
At rest: the state a model reaches once silence has run through it for long enough that
more silence changes nothing. Not the same as zero-filled, because biases keep a silent
network's state away from zero. A Linear is the exception: its only state is its input
history, which silence leaves at zero. In a Sequential a child rests against the output
of the child before it, which is not silence, so a chain is settled as a whole and a
Linear in one need not rest at zero.

**Prewarm**:
Running silence through a model before real audio so that it starts Settled and the first
block is clean. Distinct from Warmup, which is the transient that prewarming removes. Done
at load, and a reset returns the model to the state it left. (NAM Core prewarms on reset
too, by pushing more silence onto the state the model is in.) Its length is the Receptive
field for a WaveNet, half a second for an LSTM, and zero for a Linear. For a Sequential it
is what the children need for their own state, added up, plus the chain's Receptive field:
what it takes for every child to be Settled. NAM Core counts the first part alone, and
settles a chain only when the host's buffer rounds that up far enough.

**Conditioning**:
The side-chain signal fed to a WaveNet's layer arrays alongside the audio. Usually the input
signal itself; a `condition_dsp` replaces it with the output of a nested model.

**Block**:
One host buffer's worth of samples, processed in a single call. The real-time-safe unit of
work, and the fast path.
_Avoid_: Chunk, frame, window

**Real-time safe**:
Performs no heap allocation, no locking, and no system calls. A claim about the audio
thread, not a claim about speed.

## Descriptive metadata

**Metadata**:
The file's descriptive block — who captured what, with which gear, when. Never reaches the
forward pass. Every field is optional and authored by a human, so treat it as a claim rather
than a fact.

**Loudness**:
How loud a model is against NAM's standardized input, as RMS dBFS. **Not LUFS**: the
trainer applies no K-weighting and no gating.
_Avoid_: LUFS, perceived loudness

**Calibration levels**:
The analog dBu values corresponding to 0 dBFS in and out — the numbers a host needs for
gain-staging. Distinct from Loudness, which describes the model rather than the interface.

**Gear type**:
What was captured and how much of the chain — amp, pedal, full rig. Free text, not an
enumeration: the NAM trainer and TONE3000 use overlapping but different vocabularies, and
real files carry values from neither.

## The tone3000-rs handoff

[`tone3000-rs`](https://github.com/OpenSauce/tone3000-rs) is the client for the TONE3000
catalogue, and its `Model` is a third distinct sense of the word: API metadata plus a
download URL, describing a file it does not contain. That crate's `CONTEXT.md` owns the
handoff vocabulary; this one does not restate it.
