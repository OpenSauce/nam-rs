# nam-rs

[![crates.io](https://img.shields.io/crates/v/nam-rs.svg)](https://crates.io/crates/nam-rs)
[![docs.rs](https://docs.rs/nam-rs/badge.svg)](https://docs.rs/nam-rs)
[![CI](https://github.com/OpenSauce/nam-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenSauce/nam-rs/actions/workflows/ci.yml)
[![license](https://img.shields.io/crates/l/nam-rs.svg)](LICENSE)

Pure-Rust, real-time-safe inference for [Neural Amp Modeler](https://www.neuralampmodeler.com/) (NAM) `.nam` models.

Loads a `.nam` file and runs its neural-network forward pass with **no heap allocation
on the audio thread** — suitable for a JACK callback, a VST3/CLAP `process()`, or any
real-time audio graph. Output is checked against the reference Python and C++
implementations from the first sample: across 109 real captures it differs from NAM
Core by less than −129 dBFS RMS, and by at most `1.3e-5` on any one sample.

## Install

```bash
cargo add nam-rs
```

MSRV: Rust 1.77.

## Usage

```rust,no_run
use nam_rs::{Model, NamModel};

fn main() -> Result<(), nam_rs::Error> {
    // Off the audio thread: parsing, construction and buffers all allocate here.
    // The model comes back settled against silence, so the first real block is
    // clean; `model.reset()` returns it to this state.
    let file = NamModel::from_file("twin_reverb.nam")?;
    let mut model = Model::from_nam(&file)?;
    let mut block = vec![0.0_f32; 512];

    // On the audio thread, once per block: in place, no allocation. State
    // carries across calls, so block-wise output matches one whole-buffer call.
    model.process_buffer(&mut block);
    Ok(())
}
```

A model that is already in memory — a download, an archive entry, one embedded in
your binary — loads without touching the filesystem: `NamModel::from_slice()` takes
bytes and `from_json_str()` takes text. `NamModel::from_reader()` reads one from any
`io::Read`.

See [`examples/`](examples/) — `run_model.rs` checks that a file loads and produces
sane output, `streaming.rs` is the full block-wise host loop.

## What you need to know

**Sample rate.** A `.nam` expects audio at the rate it was captured
(`Model::expected_sample_rate()`, 48 kHz if the file omits it). `nam-rs` does not
resample — feed it audio at that rate, or resample in your host first. A mismatch
produces silently wrong output, because dilations and recurrence are defined in
samples, not seconds.

**Prewarm.** `Model::from_nam()` returns a model that is already settled against
silence, and `Model::reset()` returns it to that state, so there is no startup
transient and the output matches NAM Core from the first sample. A network that starts
from zero-filled history is not at rest, which is why NAM Core prewarms too. `reset()`
copies the settled state back rather than running the model again, so it allocates
nothing and is safe on the audio thread. If you need the zero-filled starting state
instead, which is what 0.4.1 and earlier gave you, use
`Model::from_nam_without_prewarm()` and `Model::reset_without_prewarm()`.

**Levels.** `Model::loudness()`, `input_level_dbu()` and `output_level_dbu()` give the
calibration numbers for gain-staging. `nam-rs` runs the forward pass only: the DC
blocker and optional loudness normalization that the reference NAM plugin applies
belong to your audio graph, not to the model.

## Supported architectures

- **WaveNet** (A1 and A2 single models) — dilated-conv forward pass.
- **LSTM** — recurrent forward pass.
- **SlimmableContainer** (A2) — a set of complete standalone submodels with a
  real-time-safe width dial as a CPU/quality trade-off.

The A2 feature set is covered, with a few exceptions — see the
[crate docs](https://docs.rs/nam-rs) for what is and isn't supported, the selection
semantics, and the `metadata` block a model browser needs.

## Performance

From `cargo bench`, standard-size fixture models, one core of an AMD Ryzen 7 5800X
(x86-64 with AVX2), release + LTO:

- WaveNet ≈0.9 µs/sample via `process_buffer` (≈23× real-time at 48 kHz) — around
  16× faster than the per-sample path, so prefer whole blocks
- LSTM ≈0.8 µs/sample (≈26× real-time). It is recurrent, so the block path is no
  faster; `process_buffer` is a loop over `process_sample`

Numbers vary with CPU and model size — run `cargo bench` on your own target.

The block conv keeps one linear history row per input channel and computes four
output channels by eight time steps at a time in registers, sixteen with AVX2 or on
aarch64, so every tap is read straight out of the history. On an x86-64 CPU with
AVX2 the conv tiles, the activations and the gating dispatch at run time to a build
compiled for AVX2; every tile width and both builds produce the same bits. The LSTM
stores its gate matrix transposed, so one input column updates all gates from a
contiguous row.

Only the vectorized `tanh` and `sigmoid` change the result: by under `1e-6` on the
fixture models driven at 0 dBFS, with the measured error against the reference
unchanged.

## Development

```bash
cargo test
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

Parity fixtures are committed under `tests/fixtures/`; regenerate them from Python NAM
with `tests/fixtures/gen_fixtures.py` (see `tests/fixtures/README.md`).

## Attribution & license

`nam-rs` is MIT-licensed (see [`LICENSE`](LICENSE)). It is a **derivative work**: the
algorithm and `.nam` weight layout are ported from the projects below. Their license
texts are reproduced in [`NOTICE`](NOTICE).

| Project | Role | License |
| --- | --- | --- |
| [neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) | Reference trainer + `.nam` exporter (source of truth for weight/config layout) | MIT |
| [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore) | Canonical C++ inference library | MIT |
| [NeuralAudio](https://github.com/mikeoliphant/NeuralAudio) | High-performance C++ NAM runtime; primary porting reference | MIT |

`.nam` model files are licensed separately by whoever captured them; `nam-rs` ships
no model files.
