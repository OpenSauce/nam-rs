//! Block-wise streaming — the way you'd actually drive nam-rs from a real-time
//! audio host (JACK callback, VST3/CLAP `process()`, etc.).
//!
//! ```bash
//! cargo run --release --example streaming -- path/to/model.nam
//! ```
//!
//! The key pattern: do all the allocating work (parse + build) once, *off* the
//! audio thread, then call `Model::process_buffer` once per audio block on the
//! hot thread. State carries across blocks, so feeding the signal block-by-block
//! gives bit-identical output to one monolithic call — this example proves it.

use nam_rs::{Model, NamModel};

/// A typical host audio block size, in samples.
const BLOCK: usize = 128;

fn main() -> Result<(), nam_rs::Error> {
    let path = std::env::args()
        .nth(1)
        .expect("usage: streaming <model.nam>");

    // --- Setup (off the audio thread): parsing and `Model::from_nam` allocate. ---
    let model = NamModel::from_file(&path)?;
    let mut amp = Model::from_nam(&model)?;

    // The sample rate the model was captured at. nam-rs does *not* resample, so a
    // real host must feed audio at this rate — compare it against the host's rate
    // (which JACK/VST3/CLAP hand you in their setup callback) and resample, or
    // refuse to load, if they differ. We stand in for the host with a constant.
    let sr = model.expected_sample_rate();
    const HOST_SAMPLE_RATE: f64 = 48_000.0;
    if sr != HOST_SAMPLE_RATE {
        eprintln!(
            "warning: host runs at {HOST_SAMPLE_RATE} Hz but the model expects {sr} Hz — \
             a real host would resample the I/O to {sr} Hz here, or the output is wrong"
        );
    }
    // Latency in samples, straight off the `Model` — no need to match the
    // architecture. WaveNet reports its receptive field; LSTM reports 0.
    let rf = amp.receptive_field();
    let summary = if rf > 0 {
        format!(
            "receptive field {rf} samples (~{:.1} ms at {sr} Hz)",
            rf as f64 / sr * 1000.0,
        )
    } else {
        "recurrent — no receptive field".to_owned()
    };
    println!("loaded {path}: {summary}");

    // Going live: settle the model against silence so the first real block is not a
    // startup transient. Still off the audio thread — this runs the forward pass over
    // `prewarm_samples()` samples (the receptive field for a WaveNet, half a second
    // for an LSTM).
    println!(
        "prewarming over {} samples of silence",
        amp.prewarm_samples()
    );
    amp.prewarm();

    // A test signal of a few blocks.
    let signal: Vec<f32> = (0..8 * BLOCK)
        .map(|i| 0.5 * (i as f32 * 0.05).sin())
        .collect();

    // --- Hot path: process one block at a time, reusing state across blocks. ---
    // In a real host this loop body *is* your `process()` callback. It allocates
    // nothing (see tests/rt_safety.rs); the host owns the block buffer.
    let mut streamed = signal.clone();
    for block in streamed.chunks_mut(BLOCK) {
        amp.process_buffer(block);
    }

    // Streaming must equal one big call — `reset()` then `prewarm()` returns the model
    // to the same settled state the first run started from.
    amp.reset();
    amp.prewarm();
    let mut oneshot = signal.clone();
    amp.process_buffer(&mut oneshot);

    let max_diff = streamed
        .iter()
        .zip(&oneshot)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!(
        "streamed {} samples in {}-sample blocks; max deviation from a single \
         whole-buffer call: {max_diff:e}",
        signal.len(),
        BLOCK,
    );
    assert_eq!(max_diff, 0.0, "block size must not change the output");

    Ok(())
}
