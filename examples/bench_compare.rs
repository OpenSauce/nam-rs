//! Times `Model::process_buffer` the way `tests/oracle/bench.cpp` times NAM Core's
//! `DSP::process`: same signal, same warm-up, same block loop, one `Instant` pair per
//! block. `tests/oracle/bench.sh` builds both and runs the whole comparison matrix.
//!
//! ```bash
//! cargo run --release --example bench_compare -- run <model.nam> <block> <samples> <out.f32>
//! cargo run --release --example bench_compare -- compare <reference.f32> <out.f32>
//! cargo run --release --example bench_compare -- signal <samples> <out.f32>
//! ```
//!
//! `run` prints `median_us p99_us mean_us` per sample and writes the timed output as
//! little-endian f32. The timer covers the block's copy in and out of the long
//! signal, as the C++ timer covers NAM Core reading and writing it. `compare` prints
//! `max_err esr pass` against the parity bounds of `tests/common` (`pass` is 1 or 0).
//! `signal` writes the input, so `bench.sh` can check both sides feed the same one.

use std::time::Instant;

use nam_rs::{Model, NamModel};

#[path = "../tests/common/mod.rs"]
mod common;

/// A multiple of every block size the driver uses, and past the receptive field of the
/// models it times.
const WARMUP: usize = 49_152;

/// Must match `signal` in `tests/oracle/bench.cpp`: computed in f64, rounded to f32.
fn signal(i: usize) -> f32 {
    let t = i as f64 / 48_000.0;
    let tau = std::f64::consts::TAU;
    (0.4 * (tau * 110.0 * t).sin() + 0.1 * (tau * 1234.5 * t).sin()) as f32
}

fn write(path: &str, samples: &[f32]) {
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("write output");
}

fn read(path: &str) -> Vec<f32> {
    std::fs::read(path)
        .expect("read output")
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn run(path: &str, block: usize, samples: usize, out: &str) {
    assert!(
        block > 0 && samples > 0 && WARMUP % block == 0 && samples % block == 0,
        "block must divide {WARMUP}, and the sample count must be a positive multiple of it"
    );
    let nam = NamModel::from_file(path).expect("load model");
    let mut model = Model::from_nam(&nam).expect("build model");

    let input: Vec<f32> = (0..WARMUP + samples).map(signal).collect();
    let mut io = vec![0.0f32; block];
    let mut output = vec![0.0f32; samples];
    let blocks = samples / block;
    let mut ns = vec![0u64; blocks];

    for chunk in input[..WARMUP].chunks(block) {
        io.copy_from_slice(chunk);
        model.process_buffer(&mut io);
    }
    for (b, (chunk, dst)) in input[WARMUP..]
        .chunks(block)
        .zip(output.chunks_mut(block))
        .enumerate()
    {
        let start = Instant::now();
        io.copy_from_slice(chunk);
        model.process_buffer(std::hint::black_box(&mut io));
        dst.copy_from_slice(&io);
        ns[b] = start.elapsed().as_nanos() as u64;
    }
    write(out, &output);

    let mean = ns.iter().sum::<u64>() as f64 / blocks as f64;
    ns.sort_unstable();
    let pick = |q: f64| ns[((blocks - 1) as f64 * q).round() as usize] as f64;
    let per_sample = |v: f64| v / block as f64 / 1000.0;
    println!(
        "{:.4} {:.4} {:.4}",
        per_sample(pick(0.5)),
        per_sample(pick(0.99)),
        per_sample(mean)
    );
}

fn compare(reference: &str, got: &str) {
    let diff = common::diff(&read(got), &read(reference));
    println!(
        "{:e} {:e} {}",
        diff.max_err,
        diff.esr,
        u8::from(diff.within_bounds())
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: bench_compare run <model.nam> <block> <samples> <out.f32> \
                 | compare <reference.f32> <out.f32> | signal <samples> <out.f32>";
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["run", model, block, samples, out] => run(
            model,
            block.parse().expect("block"),
            samples.parse().expect("samples"),
            out,
        ),
        ["compare", reference, got] => compare(reference, got),
        ["signal", samples, out] => {
            let n: usize = samples.parse().expect("samples");
            write(out, &(0..n).map(signal).collect::<Vec<_>>());
        }
        _ => {
            eprintln!("{usage}");
            std::process::exit(2);
        }
    }
}
