//! Parity harness: nam-rs output MUST equal the reference NAM implementation.
//!
//! This is the correctness oracle for the forward pass. It loads a real `.nam`
//! model plus an (input, expected-output) sample pair generated from the canonical
//! Python implementation, runs nam-rs, and asserts sample-by-sample equality within
//! a tight float tolerance.
//!
//! The fixtures are committed under `tests/fixtures/`; `gen_fixtures.py` regenerates
//! them (see `tests/fixtures/README.md`). Most comparisons here predate prewarm and
//! skip the receptive field, where torch's training forward and a streaming engine
//! that starts from zero history differ, and assert steady-state parity, where the
//! match is ~1.5e-7. The high-gain test compares from the first sample, as everything
//! in `tests/prewarm.rs` does.

use std::path::Path;

use nam_rs::{Model, NamModel, WaveNet};

mod common;

/// Max absolute per-sample deviation the committed fixtures are held to, bar the
/// high-gain one. They peak below 1 and sit far inside it. (NAM Core runs in `f32`;
/// this is the tolerance NeuralAudio uses.) The parity bounds proper, which also
/// have to hold for loud and for real models, are in `tests/common/mod.rs`; every
/// comparison here is held to those too.
const TOLERANCE: f32 = 1e-5;

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Load a JSON array of numbers as `Vec<f32>`.
fn load_samples(name: &str) -> Vec<f32> {
    let raw = std::fs::read_to_string(fixture(name))
        .unwrap_or_else(|e| panic!("missing fixture {name}: {e} (see tests/fixtures/README.md)"));
    serde_json::from_str(&raw).expect("fixture must be a JSON array of numbers")
}

#[test]
fn matches_python_reference_wavenet() {
    assert_parity("reference.nam", "input.json", "expected_output.json");
}

/// Realistic standard-architecture model (NAM Core `wavenet_a1_standard.nam`, MIT):
/// two layer-arrays, 16+8 channels, dilations 1..512, 13,802 weights — the same
/// shape real-world amp captures use. Guards the forward pass at production channel
/// sizes, not just the 131-weight minimal model.
#[test]
fn matches_python_reference_wavenet_standard() {
    assert_parity(
        "reference_standard.nam",
        "input_standard.json",
        "expected_output_standard.json",
    );
}

#[test]
fn matches_python_reference_lstm() {
    assert_parity_full_lstm(
        "reference_lstm.nam",
        "input_lstm.json",
        "expected_output_lstm.json",
    );
}

#[test]
fn matches_python_reference_lstm_standard() {
    assert_parity_full_lstm(
        "reference_lstm_standard.nam",
        "input_lstm_standard.json",
        "expected_output_lstm_standard.json",
    );
}

/// LSTM parity: full-length compare (receptive field is 1, no warmup transient).
fn assert_parity_full_lstm(model_file: &str, input_file: &str, expected_file: &str) {
    let json = std::fs::read_to_string(fixture(model_file))
        .unwrap_or_else(|e| panic!("missing fixture {model_file}: {e}"));
    let model = NamModel::from_json_str(&json).expect("parse LSTM model");
    let mut net = Model::from_nam(&model).expect("build Model");

    let mut signal = load_samples(input_file);
    let expected = load_samples(expected_file);
    assert_eq!(signal.len(), expected.len(), "fixture length mismatch");

    net.process_buffer(&mut signal);
    common::assert_parity(model_file, &signal, &expected);

    let max_err = signal
        .iter()
        .zip(&expected)
        .map(|(got, want)| (got - want).abs())
        .fold(0.0_f32, f32::max);

    assert!(
        max_err <= TOLERANCE,
        "max per-sample error {max_err} exceeds tolerance {TOLERANCE}"
    );
}

/// SlimmableContainer parity: at each slim selection, the container must reproduce
/// the corresponding submodel's reference output. Each submodel is a standalone model
/// oracled independently (make_slim_fixtures.py); the WaveNet submodels skip their
/// receptive-field warmup, the LSTM submodel (rf 0) compares full-length.
#[test]
fn matches_reference_slimmable_container() {
    let json = std::fs::read_to_string(fixture("slimmable_container.nam")).expect("read container");
    let base = NamModel::from_json_str(&json).expect("parse container");
    let input = load_samples("input_slim.json");

    // slimmable_container.nam has exactly 3 submodels (indices 0..=2); the oracle
    // fixtures are committed per index, so this range is fixed, not runtime-derived.
    for i in 0..3 {
        let expected = load_samples(&format!("expected_slim_{i}.json"));
        assert_eq!(
            input.len(),
            expected.len(),
            "fixture length mismatch (submodel {i})"
        );

        let mut model = Model::from_nam(&base).expect("build container");
        model.as_slimmable_mut().expect("is slimmable").select(i);
        let rf = model.receptive_field();

        let mut signal = input.clone();
        model.process_buffer(&mut signal);
        common::assert_parity(&format!("submodel {i}"), &signal[rf..], &expected[rf..]);

        let max_err = signal[rf..]
            .iter()
            .zip(&expected[rf..])
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= TOLERANCE,
            "submodel {i}: max steady-state error {max_err} exceeds {TOLERANCE} (skipped rf={rf})"
        );
    }
}

/// NAM Core's own `example_models/A2.nam` (added upstream in v0.6.0): a real-size A2
/// `SlimmableContainer` of two WaveNets with a 16-tap conv head and a 6347-sample
/// receptive field. Each submodel is oracled independently by NAMCore v0.6.0
/// (make_namcore_a2_fixture.py) and compared in steady state.
#[test]
fn namcore_a2_example_matches_namcore_oracle() {
    let json = std::fs::read_to_string(fixture("namcore_a2.nam")).expect("read container");
    let base = NamModel::from_json_str(&json).expect("parse container");
    let input = load_samples("input_namcore_a2.json");

    // namcore_a2.nam has exactly 2 submodels; the oracle fixtures are committed per
    // index, so this range is fixed, not runtime-derived.
    for i in 0..2 {
        let expected = load_samples(&format!("expected_namcore_a2_{i}.json"));
        assert_eq!(
            input.len(),
            expected.len(),
            "fixture length mismatch (submodel {i})"
        );

        let mut model = Model::from_nam(&base).expect("build container");
        model.as_slimmable_mut().expect("is slimmable").select(i);
        let rf = model.receptive_field();
        assert!(rf < input.len(), "input shorter than receptive field {rf}");

        let mut signal = input.clone();
        model.process_buffer(&mut signal);
        common::assert_parity(&format!("submodel {i}"), &signal[rf..], &expected[rf..]);

        let max_err = signal[rf..]
            .iter()
            .zip(&expected[rf..])
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= TOLERANCE,
            "submodel {i}: max steady-state error {max_err} exceeds {TOLERANCE} (skipped rf={rf})"
        );
    }
}

/// LeakyReLU WaveNet parity. No shipped A2 example uses LeakyReLU, so this model is
/// self-generated (make_leaky_wavenet.py) and oracled through canonical torch.
#[test]
fn matches_reference_leaky_wavenet() {
    assert_parity(
        "leaky_wavenet.nam",
        "input_leaky.json",
        "expected_output_leaky.json",
    );
}

/// The multi-tap conv head matches NAMCore: a committed, oracle-generated fixture
/// run through nam-rs must equal NAMCore's output in steady state within TOLERANCE.
/// CI-safe (no oracle/real files needed at test time).
#[test]
fn conv_head_matches_namcore_oracle() {
    let json = std::fs::read_to_string(fixture("conv_head.nam"))
        .unwrap_or_else(|e| panic!("missing fixture conv_head.nam: {e}"));
    let model = NamModel::from_json_str(&json).expect("parse conv-head model");
    let mut net = Model::from_nam(&model).expect("conv-head model builds");
    let input = load_samples("input_conv_head.json");
    let expected = load_samples("expected_conv_head.json");
    assert_eq!(input.len(), expected.len());
    let rf = net.receptive_field();
    let mut signal = input.clone();
    net.process_buffer(&mut signal);
    let max_err = signal[rf..]
        .iter()
        .zip(&expected[rf..])
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err <= TOLERANCE,
        "conv-head max steady-state error {max_err} > {TOLERANCE}"
    );
}

/// The post-stack head matches NAMCore: a committed, oracle-generated fixture run
/// through nam-rs must equal NAMCore's output in steady state within TOLERANCE.
#[test]
fn post_stack_head_matches_namcore_oracle() {
    let json = std::fs::read_to_string(fixture("post_stack_head.nam"))
        .unwrap_or_else(|e| panic!("missing fixture post_stack_head.nam: {e}"));
    let model = NamModel::from_json_str(&json).expect("parse post-stack-head model");
    let mut net = Model::from_nam(&model).expect("post-stack-head model builds");
    let input = load_samples("input_post_stack_head.json");
    let expected = load_samples("expected_post_stack_head.json");
    assert_eq!(input.len(), expected.len());
    let rf = net.receptive_field();
    let mut signal = input.clone();
    net.process_buffer(&mut signal);
    let max_err = signal[rf..]
        .iter()
        .zip(&expected[rf..])
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err <= TOLERANCE,
        "post-stack-head max steady-state error {max_err} > {TOLERANCE}"
    );
}

/// condition_dsp matches NAMCore: the nested condition_dsp output replaces the array
/// conditioning (the raw input still drives the first array's layer input). A
/// committed, oracle-generated mono fixture run through nam-rs must equal NAMCore's
/// output in steady state within TOLERANCE.
#[test]
fn condition_dsp_matches_namcore_oracle() {
    let json = std::fs::read_to_string(fixture("condition_dsp_mono.nam"))
        .unwrap_or_else(|e| panic!("missing fixture condition_dsp_mono.nam: {e}"));
    let model = NamModel::from_json_str(&json).expect("parse condition_dsp model");
    let mut net = Model::from_nam(&model).expect("condition_dsp model builds");
    let input = load_samples("input_condition_dsp.json");
    let expected = load_samples("expected_condition_dsp.json");
    assert_eq!(input.len(), expected.len());
    let rf = net.receptive_field();
    let mut signal = input.clone();
    net.process_buffer(&mut signal);
    let max_err = signal[rf..]
        .iter()
        .zip(&expected[rf..])
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err <= TOLERANCE,
        "condition_dsp max steady-state error {max_err} > {TOLERANCE}"
    );
}

/// Multi-channel-output condition_dsp matches NAMCore: the nested condition_dsp emits
/// N output channels (N == the parent arrays' `condition_size`), which become the
/// N-wide planar conditioning fed to every array (the raw input still drives the first
/// array's layer input). Uses the turnkey `wavenet_condition_dsp.nam` example
/// (`condition_size == 3`, condition_dsp out 3). The input/expected fixtures are
/// committed (oracle-generated by `make_condition_dsp_multi.py`); skips if absent.
#[test]
fn multi_channel_condition_dsp_matches_namcore_oracle() {
    if !fixture("input_condition_dsp_multi.json").exists()
        || !fixture("expected_condition_dsp_multi.json").exists()
    {
        eprintln!("skip multi_channel_condition_dsp: fixture missing");
        return;
    }
    let json = std::fs::read_to_string(fixture("wavenet_condition_dsp.nam"))
        .unwrap_or_else(|e| panic!("missing fixture wavenet_condition_dsp.nam: {e}"));
    let model = NamModel::from_json_str(&json).expect("parse multi-channel condition_dsp model");
    let mut net = Model::from_nam(&model).expect("multi-channel condition_dsp model builds");
    let input = load_samples("input_condition_dsp_multi.json");
    let expected = load_samples("expected_condition_dsp_multi.json");
    assert_eq!(input.len(), expected.len());
    let rf = net.receptive_field();
    let mut signal = input.clone();
    net.process_buffer(&mut signal);
    let max_err = signal[rf..]
        .iter()
        .zip(&expected[rf..])
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("multi_channel_condition_dsp max steady-state error: {max_err:.3e}");
    assert!(
        max_err <= TOLERANCE,
        "multi-channel condition_dsp max steady-state error {max_err} > {TOLERANCE}"
    );
}

/// End-to-end parity for the committed synthetic A2 fixtures: each `a2_*.nam` run
/// through nam-rs must equal the NAMCore oracle output in steady state within
/// TOLERANCE. CI-safe (committed fixtures; skips cleanly if any are absent).
#[test]
fn a2_synthetic_fixtures_match_namcore_oracle() {
    // Every fixture runs before anything is asserted, so one failure does not hide
    // the others.
    let mut failures = Vec::new();
    for name in [
        "grouped",
        "film",
        "gated",
        "blended",
        "head1x1",
        "bottleneck",
        // `layer1x1_post_film` outside BLENDED: applied since NAMCore v0.6.0 (#65).
        "layer1x1_film_none",
        "layer1x1_film_gated",
        // `head_dilation` on a multi-tap head, which NAM Core v0.6.0 reads (#38).
        "head_dilation",
    ] {
        let model_file = format!("a2_{name}.nam");
        let in_file = format!("input_a2_{name}.json");
        let exp_file = format!("expected_a2_{name}.json");
        if !fixture(&model_file).exists() || !fixture(&exp_file).exists() {
            eprintln!("skip a2_{name}: fixture missing");
            continue;
        }
        let json = std::fs::read_to_string(fixture(&model_file)).unwrap();
        let model = NamModel::from_json_str(&json).expect("parse a2 synthetic");
        let mut net = Model::from_nam(&model).expect("a2 synthetic builds");
        let input = load_samples(&in_file);
        let expected = load_samples(&exp_file);
        assert_eq!(input.len(), expected.len());
        let rf = net.receptive_field();
        let mut signal = input.clone();
        net.process_buffer(&mut signal);
        let max_err = signal[rf..]
            .iter()
            .zip(&expected[rf..])
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("a2_{name}: max steady-state err {max_err:.3e}");
        if max_err > TOLERANCE {
            failures.push(format!("a2_{name}: {max_err:e}"));
        }
    }
    assert!(
        failures.is_empty(),
        "max steady-state err > {TOLERANCE}: {failures:?}"
    );
}

/// A model whose output is far above full scale: NAM Core's `slimmable_wavenet.nam`
/// example peaks near 60. An `f32` rounding error grows with the output level, so
/// this is the fixture a fixed absolute tolerance cannot hold (it is `2e-5` off in
/// places, and as accurate as any other model relative to its level). The parity
/// bounds scale the per-sample limit by the reference's peak for exactly this case.
/// Both sides are prewarmed and compared from the first sample.
///
/// The real captures in `tests/examples/` are checked the same way, from the first
/// sample, by `real_a2_captures_match_namcore_oracle_from_sample_zero` in
/// `tests/prewarm.rs`.
#[test]
fn high_gain_model_matches_namcore_oracle() {
    let json = std::fs::read_to_string(fixture("slimmable_wavenet.nam")).unwrap();
    let model = NamModel::from_json_str(&json).expect("parse slimmable_wavenet");
    let mut net = Model::from_nam(&model).expect("slimmable_wavenet builds");
    let mut got = load_samples("input_standard.json");
    net.process_buffer(&mut got);
    let want = load_samples("expected_slimmable_wavenet.json");

    let diff = common::assert_parity("slimmable_wavenet.nam", &got, &want);
    eprintln!("slimmable_wavenet.nam: {diff}");
    assert!(
        diff.peak > 10.0,
        "this fixture is here for its output level, but peaks at {}",
        diff.peak
    );
}

/// Load `model_file`, run `input_file` through it, and assert steady-state parity
/// against `expected_file` within [`TOLERANCE`].
fn assert_parity(model_file: &str, input_file: &str, expected_file: &str) {
    let json = std::fs::read_to_string(fixture(model_file))
        .unwrap_or_else(|e| panic!("missing fixture {model_file}: {e}"));
    let model = NamModel::from_json_str(&json).expect("parse reference model");

    let mut wn = WaveNet::new(&model).expect("build WaveNet");
    let mut signal = load_samples(input_file);
    let expected = load_samples(expected_file);
    assert_eq!(signal.len(), expected.len(), "fixture length mismatch");

    wn.process_buffer(&mut signal);

    // Skip the receptive-field warmup. The reference fixture comes from torch's
    // `_WaveNet.forward`, which pre-pads the whole input with zeros and propagates
    // each layer's bias/activation through the stack. A streaming engine (this crate,
    // and NAM Core / NeuralAudio) instead starts every layer from a zero-filled
    // history buffer. The two conventions provably agree once the receptive field
    // fills, but differ over the first `rf` samples (a ~0.5 ms startup transient at
    // 48 kHz). We assert parity over the steady state — the part a host actually
    // hears across buffer boundaries — where the match is ~1.5e-7.
    let rf = wn.receptive_field();
    assert!(
        signal.len() > rf,
        "fixture shorter than the receptive field"
    );

    let max_err = signal[rf..]
        .iter()
        .zip(&expected[rf..])
        .map(|(got, want)| (got - want).abs())
        .fold(0.0_f32, f32::max);

    assert!(
        max_err <= TOLERANCE,
        "max steady-state per-sample error {max_err} exceeds tolerance {TOLERANCE} \
         (compared samples {rf}..{})",
        signal.len()
    );
}
