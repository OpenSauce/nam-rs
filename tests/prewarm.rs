//! Prewarm harness: a model from `Model::from_nam`, or after `Model::reset`, MUST
//! equal a prewarmed reference from the very first sample.
//!
//! Every reference settles a model against silence before real audio: NAM Core's
//! `Reset()` prewarms, and torch's forward pre-pads with zeros. `Model::from_nam`
//! does the same, so here nothing is skipped. (Most of `tests/parity.rs` predates
//! this and skips the receptive field.)
//!
//! The opt-out, `Model::from_nam_without_prewarm` / `Model::reset_without_prewarm`,
//! must give the zero-filled starting state instead: NAM Core with prewarm off, and
//! this crate's own behaviour through 0.4.1.
//!
//! Expected numbers come from the references, never hand-authored: the NAMCore oracle
//! outputs (prewarmed, and zero-init), the torch outputs, and `prewarm_samples.json`.
//! See `tests/fixtures/make_prewarm_fixtures.py`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use nam_rs::{Linear, Lstm, Model, ModelConfig, NamModel, WaveNet};

mod common;

/// The per-sample tolerance the committed fixtures are held to, as in
/// `tests/parity.rs`. The real captures are held to the parity bounds in
/// `tests/common/mod.rs`.
const TOLERANCE: f32 = 1e-5;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn load_samples(name: &str) -> Vec<f32> {
    let raw = std::fs::read_to_string(fixture(name))
        .unwrap_or_else(|e| panic!("missing fixture {name}: {e} (see tests/fixtures/README.md)"));
    serde_json::from_str(&raw).expect("fixture must be a JSON array of numbers")
}

fn parse(model_file: &str) -> NamModel {
    let json = std::fs::read_to_string(fixture(model_file))
        .unwrap_or_else(|e| panic!("missing fixture {model_file}: {e}"));
    NamModel::from_json_str(&json).expect("parse model")
}

/// A fixture model as raw JSON, for nesting in a file assembled by a test.
fn load_json(model_file: &str) -> serde_json::Value {
    let json = std::fs::read_to_string(fixture(model_file))
        .unwrap_or_else(|e| panic!("missing fixture {model_file}: {e}"));
    serde_json::from_str(&json).expect("fixture model must be JSON")
}

/// The default: a settled model.
fn build(model_file: &str) -> Model {
    Model::from_nam(&parse(model_file)).expect("build model")
}

/// The opt-out: a model at its zero-filled starting state.
fn build_without_prewarm(model_file: &str) -> Model {
    Model::from_nam_without_prewarm(&parse(model_file)).expect("build model")
}

fn run(model: &mut Model, input: &[f32]) -> Vec<f32> {
    let mut signal = input.to_vec();
    model.process_buffer(&mut signal);
    signal
}

/// Largest absolute difference over EVERY sample: no receptive-field skip.
fn max_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, f32::max)
}

/// Plain `from_nam`, run `input_file`, compare the whole output to `expected_file`.
/// Every fixture that comes through here is held to the parity bounds on the way;
/// the callers then hold it to the tighter per-sample `TOLERANCE` as well.
fn default_err(model_file: &str, input_file: &str, expected_file: &str) -> f32 {
    let got = run(&mut build(model_file), &load_samples(input_file));
    let want = load_samples(expected_file);
    common::assert_parity(model_file, &got, &want);
    max_err(&got, &want)
}

/// Select submodel `i` if the model is a container; a no-op otherwise.
fn select(model: &mut Model, i: usize) {
    if let Some(s) = model.as_slimmable_mut() {
        s.select(i);
    }
}

/// Run audio through every submodel so none of them is left in its starting state.
fn dirty(model: &mut Model, input: &[f32], submodels: usize) {
    for j in 0..submodels {
        select(model, j);
        run(model, input);
    }
}

/// (model, input, number of submodels) covering every architecture: a deep WaveNet,
/// a WaveNet with a multi-channel `condition_dsp`, a WaveNet conditioned by an LSTM,
/// two LSTMs (one of which does not start settled), a mixed container, a
/// real-size A2 container, a Linear with a bias, a WaveNet conditioned by one, and
/// three Sequential chains: a WaveNet then a Linear, an LSTM that does not start
/// settled then a Linear, and one whose children are a container and another chain.
const STATE_CASES: [(&str, &str, usize); 12] = [
    ("reference_standard.nam", "input_standard.json", 1),
    (
        "wavenet_condition_dsp.nam",
        "input_condition_dsp_multi.json",
        1,
    ),
    ("condition_dsp_lstm.nam", "input_lstm.json", 1),
    ("reference_lstm_standard.nam", "input_lstm_standard.json", 1),
    ("lstm_unsettled.nam", "input_lstm.json", 1),
    ("slimmable_container.nam", "input_slim.json", 3),
    ("namcore_a2.nam", "input_namcore_a2.json", 2),
    ("linear_short_bias.nam", "input.json", 1),
    ("condition_dsp_linear.nam", "input.json", 1),
    ("sequential_wavenet_linear.nam", "input.json", 1),
    ("sequential_unsettled.nam", "input_lstm.json", 1),
    ("sequential_nested.nam", "input.json", 1),
];

// ---------------------------------------------------------------------------
// The default: from_nam and reset() give a settled model.
// ---------------------------------------------------------------------------

/// The committed NAMCore oracle outputs are prewarmed runs. A plain `from_nam` model
/// matches them from sample 0: no `prewarm()` call, no receptive-field skip.
#[test]
fn from_nam_wavenet_matches_namcore_oracle_from_sample_zero() {
    for (model, input, expected) in [
        (
            "a2_grouped.nam",
            "input_a2_grouped.json",
            "expected_a2_grouped.json",
        ),
        ("a2_film.nam", "input_a2_film.json", "expected_a2_film.json"),
        (
            "a2_gated.nam",
            "input_a2_gated.json",
            "expected_a2_gated.json",
        ),
        (
            "a2_blended.nam",
            "input_a2_blended.json",
            "expected_a2_blended.json",
        ),
        (
            "a2_head1x1.nam",
            "input_a2_head1x1.json",
            "expected_a2_head1x1.json",
        ),
        (
            "a2_bottleneck.nam",
            "input_a2_bottleneck.json",
            "expected_a2_bottleneck.json",
        ),
        (
            "a2_layer1x1_film_none.nam",
            "input_a2_layer1x1_film_none.json",
            "expected_a2_layer1x1_film_none.json",
        ),
        (
            "a2_layer1x1_film_gated.nam",
            "input_a2_layer1x1_film_gated.json",
            "expected_a2_layer1x1_film_gated.json",
        ),
        (
            "a2_head_dilation.nam",
            "input_a2_head_dilation.json",
            "expected_a2_head_dilation.json",
        ),
        (
            "conv_head.nam",
            "input_conv_head.json",
            "expected_conv_head.json",
        ),
        (
            "post_stack_head.nam",
            "input_post_stack_head.json",
            "expected_post_stack_head.json",
        ),
        (
            "condition_dsp_mono.nam",
            "input_condition_dsp.json",
            "expected_condition_dsp.json",
        ),
        (
            "wavenet_condition_dsp.nam",
            "input_condition_dsp_multi.json",
            "expected_condition_dsp_multi.json",
        ),
    ] {
        let err = default_err(model, input, expected);
        eprintln!("{model}: from_nam max err from sample 0 = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "{model}: from_nam max error {err} > {TOLERANCE} (all samples)"
        );
    }
}

/// `head_dilation` spaces out the taps of a layer array's head rechannel, as a
/// layer's dilation spaces out its own. NAM Core v0.6.0 reads it from the nested
/// `head` block, default 1. `a2_head_dilation.nam` sets it to 3 on a 4-tap head, and
/// no other fixture sets it at all.
///
/// Compared from the first sample, so the prewarm length has to count the dilated
/// taps too: 16 samples here, where the same head undilated needs 10.
///
/// The second half is what ignoring the key gives, which is what this crate did
/// through 0.4.1: the same file with the key at its default is outside the parity
/// bounds. So the fixture can tell the two apart.
#[test]
fn head_dilation_matches_namcore_oracle_from_sample_zero() {
    let nam = parse("a2_head_dilation.nam");
    let input = load_samples("input_a2_head_dilation.json");
    let want = load_samples("expected_a2_head_dilation.json");

    let mut model = Model::from_nam(&nam).expect("build model");
    let got = run(&mut model, &input);
    let diff = common::diff(&got, &want);
    eprintln!("a2_head_dilation.nam: {diff}");
    assert!(diff.within_bounds(), "a2_head_dilation.nam: {diff}");
    assert!(
        diff.max_err <= TOLERANCE,
        "a2_head_dilation.nam: from_nam max error {} > {TOLERANCE} (all samples)",
        diff.max_err
    );

    let mut undilated = nam.clone();
    let ModelConfig::WaveNet(cfg) = &mut undilated.config else {
        panic!("a2_head_dilation.nam is a WaveNet");
    };
    assert_eq!(cfg.layers[0].head_dilation, 3);
    cfg.layers[0].head_dilation = 1;
    let mut model = Model::from_nam(&undilated).expect("build undilated model");
    let got = run(&mut model, &input);
    let diff = common::diff(&got, &want);
    eprintln!("a2_head_dilation.nam with head_dilation ignored: {diff}");
    assert!(
        !diff.within_bounds(),
        "ignoring head_dilation should be outside the parity bounds: {diff}"
    );
}

/// LSTM against the prewarmed NAMCore oracle. NAMCore pushes its half second of
/// silence in whole buffers, so it actually pushes a little more than
/// `GetPrewarmSamples()`; the state has settled by then, so the outputs agree.
///
/// The trainer exports an initial state that is already settled, so the two stock
/// fixtures match with or without prewarm. `lstm_unsettled.nam` starts away from the
/// settled state: it is far off without prewarm, and it is the case that shows the
/// default doing its job.
#[test]
fn from_nam_lstm_matches_namcore_oracle_from_sample_zero() {
    for (model, input, expected, starts_settled) in [
        (
            "reference_lstm.nam",
            "input_lstm.json",
            "expected_lstm_prewarmed.json",
            true,
        ),
        (
            "reference_lstm_standard.nam",
            "input_lstm_standard.json",
            "expected_lstm_standard_prewarmed.json",
            true,
        ),
        (
            "lstm_unsettled.nam",
            "input_lstm.json",
            "expected_lstm_unsettled_prewarmed.json",
            false,
        ),
    ] {
        let err = default_err(model, input, expected);
        eprintln!("{model}: from_nam max err from sample 0 = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "{model}: from_nam max error {err} > {TOLERANCE} (all samples)"
        );

        let cold = run(&mut build_without_prewarm(model), &load_samples(input));
        let cold_err = max_err(&cold, &load_samples(expected));
        eprintln!("{model}: without prewarm, max err from sample 0 = {cold_err:.3e}");
        if !starts_settled {
            assert!(
                cold_err > 100.0 * TOLERANCE,
                "{model}: expected a startup transient without prewarm, got {cold_err}"
            );
        }
    }
}

/// `from_nam` on `nam`, which is `lstm_unsettled_no_rate.nam` under some spelling of
/// "no sample rate", against NAM Core's settled output for that file.
fn assert_matches_settled_namcore_from_sample_zero(what: &str, nam: &NamModel) {
    let input = load_samples("input_lstm.json");
    let want = load_samples("expected_lstm_unsettled_no_rate_prewarmed.json");

    let mut model = Model::from_nam(nam).expect("build lstm");
    let diff = common::diff(&run(&mut model, &input), &want);
    eprintln!("lstm_unsettled_no_rate.nam, {what}: from_nam vs NAM Core: {diff}");
    assert!(diff.within_bounds(), "{what}: {diff}");
    assert!(
        diff.max_err <= TOLERANCE,
        "{what}: from_nam max error {} > {TOLERANCE} (all samples)",
        diff.max_err
    );

    // The fixture can tell a settled model from one that is not: from the initial
    // state stored in the file the output is far off.
    let mut cold = Model::from_nam_without_prewarm(nam).expect("build lstm");
    let cold_err = max_err(&run(&mut cold, &input), &want);
    assert!(
        cold_err > 100.0 * TOLERANCE,
        "{what}: expected a startup transient without prewarm, got {cold_err}"
    );
}

/// An LSTM whose file states no `sample_rate`, against a NAM Core that has settled.
///
/// NAM Core does not know such a file's rate, so its `GetPrewarmSamples()` is 1, and
/// since it pushes silence in whole buffers the model gets one buffer of it, of
/// whatever size the host resets with. This crate is never told a buffer size. It
/// takes the unknown rate as 48 kHz and pushes half a second, which settles the
/// model.
///
/// `expected_lstm_unsettled_no_rate_prewarmed.json` is NAM Core reset with a
/// 2048-sample buffer: the oracle harness resets with the length of its input. That
/// is long enough to settle `lstm_unsettled_no_rate.nam`, so NAM Core's output is,
/// value for value, what it gives for the same model stating 48 kHz, and `from_nam`
/// matches it from the first sample. The next test is the case where NAM Core's
/// buffer is too short for that.
#[test]
fn from_nam_lstm_stating_no_sample_rate_matches_a_settled_namcore_from_sample_zero() {
    assert_eq!(
        load_samples("expected_lstm_unsettled_no_rate_prewarmed.json"),
        load_samples("expected_lstm_unsettled_prewarmed.json"),
        "settled, NAM Core gives what it gives for the file that states 48 kHz"
    );

    let nam = parse("lstm_unsettled_no_rate.nam");
    assert_eq!(nam.sample_rate, None);
    assert_matches_settled_namcore_from_sample_zero("no sample_rate", &nam);
}

/// The same file where NAM Core has not settled: reset with a 64-sample buffer, as a
/// host that resets it with a buffer that short would. (The NAM plugin resets with 2048.)
/// (`expected_lstm_unsettled_no_rate_buffer_64.json` is the oracle on the first 64
/// samples of the input, and the harness resets with the length of its input.)
///
/// This is the known difference from NAM Core. It has pushed one buffer, 64 samples of
/// silence, through a model that takes about 1350 to come to rest, so it starts 0.35
/// away from its own settled output, and `from_nam` is that far from it. The
/// difference is in the starting state and nowhere else: push NAM Core's 64 samples
/// through a model built without prewarm and the two agree. Pushing the 1 sample
/// that NAM Core's `GetPrewarmSamples()` reports does not get there either.
#[test]
fn namcore_pushes_one_host_buffer_through_an_lstm_stating_no_sample_rate() {
    const BUFFER: usize = 64;
    let nam = parse("lstm_unsettled_no_rate.nam");
    let input = &load_samples("input_lstm.json")[..BUFFER];
    let want = load_samples("expected_lstm_unsettled_no_rate_buffer_64.json");
    assert_eq!(want.len(), BUFFER);

    // The file's initial state, then `silence` samples of silence, then the input.
    let after_silence = |silence: usize| {
        let mut model = Model::from_nam_without_prewarm(&nam).expect("build lstm");
        run(&mut model, &vec![0.0; silence]);
        run(&mut model, input)
    };

    // What NAM Core did: one buffer.
    let diff = common::diff(&after_silence(BUFFER), &want);
    eprintln!("after one {BUFFER}-sample buffer of silence vs NAM Core: {diff}");
    assert!(diff.within_bounds(), "one buffer of silence: {diff}");
    assert!(
        diff.max_err <= TOLERANCE,
        "one buffer of silence: max error {} > {TOLERANCE}",
        diff.max_err
    );

    // Not the single sample it reports.
    let diff = common::diff(&after_silence(1), &want);
    eprintln!("after 1 sample of silence vs NAM Core: {diff}");
    assert!(
        !diff.within_bounds(),
        "1 sample of silence should not reproduce a 64-sample buffer: {diff}"
    );

    // And not the settled model `from_nam` returns: NAM Core is not settled here.
    let mut settled = Model::from_nam(&nam).expect("build lstm");
    let got = run(&mut settled, input);
    let diff = common::diff(&got, &want);
    eprintln!("from_nam vs NAM Core at a {BUFFER}-sample buffer: {diff}");
    assert!(
        !diff.within_bounds(),
        "NAM Core is not expected to have settled after {BUFFER} samples: {diff}"
    );
    // The same samples do match NAM Core once its buffer is long enough.
    let settled_want = load_samples("expected_lstm_unsettled_no_rate_prewarmed.json");
    common::assert_parity(
        "from_nam vs a settled NAM Core",
        &got,
        &settled_want[..BUFFER],
    );
}

/// `"sample_rate": -1` is NAM Core's own value for a rate it does not know, and it
/// runs a file that states it exactly as it runs one with no key
/// (`make_prewarm_fixtures.py` checks that on the oracle). So the same reference
/// holds, and `from_nam` settles such a file the same way.
#[test]
fn from_nam_lstm_stating_sample_rate_minus_one_is_run_as_one_stating_none() {
    let mut nam = parse("lstm_unsettled_no_rate.nam");
    nam.sample_rate = Some(-1.0);
    assert_matches_settled_namcore_from_sample_zero("sample_rate -1", &nam);
}

/// Set `sample_rate` on a file and on every model nested in it, or remove it.
fn set_sample_rate(model: &mut serde_json::Value, rate: Option<f64>) {
    let fields = model.as_object_mut().expect("a model is a JSON object");
    match rate {
        Some(rate) => fields.insert("sample_rate".into(), rate.into()),
        None => fields.remove("sample_rate"),
    };
    let config = &mut model["config"];
    if config.get("condition_dsp").is_some_and(|c| c.is_object()) {
        set_sample_rate(&mut config["condition_dsp"], rate);
    }
    if let Some(submodels) = config.get_mut("submodels").and_then(|s| s.as_array_mut()) {
        for submodel in submodels {
            set_sample_rate(&mut submodel["model"], rate);
        }
    }
}

/// An LSTM whose rate NAM Core takes as unknown, no `sample_rate` or `-1`, is
/// prewarmed as the same LSTM stating 48 kHz is, wherever it sits: on its own, as a
/// WaveNet's `condition_dsp`, and as a container's submodel. Same prewarm length,
/// and the same output bit for bit.
///
/// The LSTM is `lstm_unsettled.nam`, so a prewarm that stopped short would show: the
/// 1 sample NAM Core reports leaves it 0.56 away on its own.
#[test]
fn an_lstm_of_unknown_sample_rate_is_prewarmed_as_at_48_khz_wherever_it_sits() {
    let input = load_samples("input_lstm.json");
    let lstm = load_json("lstm_unsettled.nam");
    let mut conditioned = load_json("condition_dsp_mono.nam");
    conditioned["config"]["condition_dsp"] = lstm.clone();
    let container = serde_json::json!({
        "version": "0.7.0",
        "architecture": "SlimmableContainer",
        "config": { "submodels": [
            { "max_value": 0.5, "model": lstm.clone() },
            { "max_value": 1.0, "model": load_json("reference.nam") },
        ]},
        "weights": [],
    });

    for (what, file, submodel) in [
        ("on its own", lstm, None),
        ("as a condition_dsp", conditioned, None),
        ("as a submodel", container, Some(0)),
    ] {
        let build_at = |rate: Option<f64>| {
            let mut file = file.clone();
            set_sample_rate(&mut file, rate);
            let nam = NamModel::from_json_str(&file.to_string()).expect("parse");
            let mut model = Model::from_nam(&nam).expect("build");
            if let Some(index) = submodel {
                select(&mut model, index);
            }
            model
        };
        let mut stated = build_at(Some(48_000.0));
        let want_samples = stated.prewarm_samples();
        assert!(want_samples >= 24_000, "{what}: {want_samples}");
        let want = run(&mut stated, &input);

        for unknown in [None, Some(-1.0)] {
            let mut model = build_at(unknown);
            assert_eq!(
                model.prewarm_samples(),
                want_samples,
                "{what}, sample_rate {unknown:?}: prewarm length"
            );
            assert!(
                run(&mut model, &input) == want,
                "{what}, sample_rate {unknown:?}: output differs from the 48 kHz file's"
            );
        }
    }
}

/// A WaveNet conditioned by an LSTM: the one case where the prewarm length is longer
/// than the receptive field, because NAM Core gives the nested LSTM its half second.
/// (The exact count is pinned against NAMCore in `prewarm_samples_match_namcore`.)
#[test]
fn from_nam_lstm_conditioned_wavenet_matches_namcore_oracle_from_sample_zero() {
    let model = build("condition_dsp_lstm.nam");
    assert!(
        model.prewarm_samples() > model.receptive_field(),
        "prewarm_samples {} should exceed receptive_field {}",
        model.prewarm_samples(),
        model.receptive_field()
    );

    let err = default_err(
        "condition_dsp_lstm.nam",
        "input_lstm.json",
        "expected_condition_dsp_lstm_prewarmed.json",
    );
    eprintln!("condition_dsp_lstm.nam: from_nam max err from sample 0 = {err:.3e}");
    assert!(
        err <= TOLERANCE,
        "condition_dsp_lstm.nam: from_nam max error {err} > {TOLERANCE} (all samples)"
    );
}

/// (model, input, NAM Core oracle output) for the Linear fixtures
/// (`make_linear_fixtures.py`). NAM Core convolves the two short responses directly
/// and the 6000-tap one with its partitioned FFT; this crate convolves all three
/// directly.
const LINEAR_CASES: [(&str, &str, &str); 3] = [
    (
        "linear_short.nam",
        "input.json",
        "expected_linear_short.json",
    ),
    (
        "linear_short_bias.nam",
        "input.json",
        "expected_linear_short_bias.json",
    ),
    (
        "linear_long.nam",
        "input_standard.json",
        "expected_linear_long.json",
    ),
];

/// A Linear matches NAM Core from sample 0, with a bias and without, and whichever
/// of its two convolutions NAM Core picked for the length of the response.
#[test]
fn from_nam_linear_matches_namcore_oracle_from_sample_zero() {
    for (model, input, expected) in LINEAR_CASES {
        let mut built = build(model);
        assert!(matches!(built, Model::Linear(_)), "{model}");
        let got = run(&mut built, &load_samples(input));
        let diff = common::assert_parity(model, &got, &load_samples(expected));
        eprintln!("{model}: from_nam vs NAM Core from sample 0: {diff}");
        assert!(
            diff.max_err <= TOLERANCE,
            "{model}: from_nam max error {} > {TOLERANCE} (all samples)",
            diff.max_err
        );
    }
}

/// A Linear has nothing to prewarm, as in NAM Core: silence leaves its zero-filled
/// history as it is, bias or no bias. So the default, the opt-out and the raw
/// constructor are one and the same model, bit for bit.
#[test]
fn a_linear_starts_settled_however_it_is_built() {
    for (model_file, input_file, _) in LINEAR_CASES {
        let input = load_samples(input_file);
        let want = run(&mut build(model_file), &input);
        assert_eq!(build(model_file).prewarm_samples(), 0, "{model_file}");

        assert_eq!(
            run(&mut build_without_prewarm(model_file), &input),
            want,
            "{model_file}: from_nam_without_prewarm != from_nam"
        );

        let mut raw = Linear::new(&parse(model_file)).expect("build linear");
        let mut got = input.clone();
        raw.process_buffer(&mut got);
        assert_eq!(got, want, "{model_file}: Linear::new != from_nam");
    }
}

/// A Linear nested as a WaveNet's `condition_dsp`. NAM Core starts a WaveNet's prewarm
/// length from its `condition_dsp`'s, which for a Linear is 0, so here the prewarm is
/// shorter than the receptive field, and still enough: the nested Linear puts out
/// its bias from the first sample of silence. (The exact count is pinned against
/// NAM Core in `prewarm_samples_match_namcore`.)
#[test]
fn from_nam_linear_conditioned_wavenet_matches_namcore_oracle_from_sample_zero() {
    let model = build("condition_dsp_linear.nam");
    assert!(
        model.prewarm_samples() < model.receptive_field(),
        "prewarm_samples {} should be below receptive_field {}",
        model.prewarm_samples(),
        model.receptive_field()
    );

    let err = default_err(
        "condition_dsp_linear.nam",
        "input.json",
        "expected_condition_dsp_linear.json",
    );
    eprintln!("condition_dsp_linear.nam: from_nam max err from sample 0 = {err:.3e}");
    assert!(
        err <= TOLERANCE,
        "condition_dsp_linear.nam: from_nam max error {err} > {TOLERANCE} (all samples)"
    );
}

/// Linear submodels in a container: each selection reproduces the NAM Core oracle
/// output of that submodel run on its own, as a container's output is its active
/// submodel's.
#[test]
fn a_container_of_linear_submodels_matches_each_submodels_oracle() {
    let submodels = [&LINEAR_CASES[0], &LINEAR_CASES[1]];
    let container = serde_json::json!({
        "version": "0.7.0",
        "architecture": "SlimmableContainer",
        "sample_rate": 48000,
        "config": { "submodels": [
            { "max_value": 0.5, "model": load_json(submodels[0].0) },
            { "max_value": 1.0, "model": load_json(submodels[1].0) },
        ]},
        "weights": [],
    });
    let nam = NamModel::from_json_str(&container.to_string()).expect("parse container");

    for (i, (model_file, input_file, expected_file)) in submodels.into_iter().enumerate() {
        let input = load_samples(input_file);
        let want = load_samples(expected_file);
        let mut model = Model::from_nam(&nam).expect("build container");
        select(&mut model, i);
        let got = run(&mut model, &input);
        common::assert_parity(
            &format!("container submodel {i} ({model_file})"),
            &got,
            &want,
        );

        // And after other audio and a switch away and back with a reset.
        dirty(&mut model, &input, 2);
        let slim = model.as_slimmable_mut().expect("is slimmable");
        slim.select(1 - i);
        slim.select_and_reset(i);
        assert_eq!(run(&mut model, &input), got, "submodel {i} after a reset");
    }
}

/// (model, input, NAM Core oracle output) for the Sequential fixtures
/// (`make_sequential_fixtures.py`): a WaveNet then a Linear, an LSTM then a Linear,
/// a chain of three that states no sample rate of its own, a chain whose LSTM does
/// not start settled, and a chain whose children are a container and another chain.
const SEQUENTIAL_CASES: [(&str, &str, &str); 5] = [
    (
        "sequential_wavenet_linear.nam",
        "input.json",
        "expected_sequential_wavenet_linear.json",
    ),
    (
        "sequential_lstm_linear.nam",
        "input_lstm.json",
        "expected_sequential_lstm_linear.json",
    ),
    (
        "sequential_three.nam",
        "input.json",
        "expected_sequential_three.json",
    ),
    (
        "sequential_unsettled.nam",
        "input_lstm.json",
        "expected_sequential_unsettled.json",
    ),
    (
        "sequential_nested.nam",
        "input.json",
        "expected_sequential_nested.json",
    ),
];

/// The children of a Sequential fixture, as the files they are.
fn children(model_file: &str) -> Vec<NamModel> {
    match parse(model_file).config {
        ModelConfig::Sequential(cfg) => cfg.models,
        other => panic!("{model_file}: expected a Sequential, got {other:?}"),
    }
}

/// A Sequential matches NAM Core from sample 0: each child on the output of the one
/// before it, and the chain settled as NAM Core's is once its prewarm has run long
/// enough (the oracle's has; see `make_sequential_fixtures.py`).
#[test]
fn from_nam_sequential_matches_namcore_oracle_from_sample_zero() {
    for (model, input, expected) in SEQUENTIAL_CASES {
        let mut built = build(model);
        assert!(matches!(built, Model::Sequential(_)), "{model}");
        let got = run(&mut built, &load_samples(input));
        let diff = common::assert_parity(model, &got, &load_samples(expected));
        eprintln!("{model}: from_nam vs NAM Core from sample 0: {diff}");
        assert!(
            diff.max_err <= TOLERANCE,
            "{model}: from_nam max error {} > {TOLERANCE} (all samples)",
            diff.max_err
        );
    }
}

/// A chain is settled as a chain. Settling each child on its own against silence
/// and then running them in series is a different start: a settled model with
/// biases rests at a constant that is not zero, so the child behind it has that in
/// its history, not silence. NAM Core prewarms the chain as one, and the oracle
/// output tells the two apart.
#[test]
fn a_sequential_settles_as_a_chain_not_child_by_child() {
    for (model_file, input_file, expected_file) in [SEQUENTIAL_CASES[0], SEQUENTIAL_CASES[3]] {
        let want = load_samples(expected_file);
        let mut signal = load_samples(input_file);
        for child in children(model_file) {
            Model::from_nam(&child)
                .expect("build child")
                .process_buffer(&mut signal);
        }
        let err = max_err(&signal, &want);
        eprintln!("{model_file}: children settled one by one are {err:.3e} off the oracle");
        assert!(
            err > TOLERANCE,
            "{model_file}: settling child by child unexpectedly matches the oracle ({err})"
        );
    }

    // The difference is in how the chain starts, not in what it computes: once the
    // last child's history holds only real output, the two agree. (Only for the
    // chain without an LSTM, whose memory has an end.)
    let (model_file, input_file, expected_file) = SEQUENTIAL_CASES[0];
    let want = load_samples(expected_file);
    let mut signal = load_samples(input_file);
    for child in children(model_file) {
        Model::from_nam(&child)
            .expect("build child")
            .process_buffer(&mut signal);
    }
    let rf = build(model_file).receptive_field();
    let err = max_err(&signal[rf..], &want[rf..]);
    assert!(
        err <= TOLERANCE,
        "{model_file}: {err} past the receptive field"
    );
}

/// (model, an input for it) for every committed Sequential: the five above and the
/// chain at realistic size, NAM's standard WaveNet then a 6000-tap Linear.
const EVERY_SEQUENTIAL: [(&str, &str); 6] = [
    ("sequential_wavenet_linear.nam", "input.json"),
    ("sequential_lstm_linear.nam", "input_lstm.json"),
    ("sequential_three.nam", "input.json"),
    ("sequential_unsettled.nam", "input_lstm.json"),
    ("sequential_nested.nam", "input.json"),
    (
        "sequential_standard_linear_long.nam",
        "input_namcore_a2.json",
    ),
];

/// The promise of `prewarm_samples()`: that much silence settles the model. A host
/// that builds without prewarm and pushes it itself lands exactly where `from_nam`
/// does. For a chain the length is what the children need for their own state plus
/// the chain's receptive field, so that each child's history fills with the resting
/// output of the one before it.
///
/// Checked on every Sequential fixture, and on a container whose submodels are
/// chains, where the length is the active submodel's.
#[test]
fn prewarm_samples_of_silence_settle_a_sequential() {
    // A few hundred samples tell two states apart, and keep the 6000-tap chain cheap.
    const PROBE: usize = 512;
    for (model_file, input_file) in EVERY_SEQUENTIAL {
        let input = &load_samples(input_file)[..PROBE];
        let mut settled = build(model_file);
        let silence = settled.prewarm_samples();
        let want = run(&mut settled, input);

        let mut by_hand = build_without_prewarm(model_file);
        assert_eq!(by_hand.prewarm_samples(), silence);
        run(&mut by_hand, &vec![0.0; silence]);
        assert_eq!(
            run(&mut by_hand, input),
            want,
            "{model_file}: without prewarm + {silence} samples of silence != from_nam"
        );

        // `prewarm()` pushes the same silence. (Not repeated on the long chain,
        // which takes a second to build in a debug build.)
        if model_file != REALISTIC_CHAIN {
            let mut prewarmed = build_without_prewarm(model_file);
            prewarmed.prewarm();
            assert_eq!(
                run(&mut prewarmed, input),
                want,
                "{model_file}: without prewarm + prewarm() != from_nam"
            );
        }
    }

    let files = ["sequential_unsettled.nam", "sequential_wavenet_linear.nam"];
    let container = serde_json::json!({
        "version": "0.7.0",
        "architecture": "SlimmableContainer",
        "sample_rate": 48000,
        "config": { "submodels": [
            { "max_value": 0.5, "model": load_json(files[0]) },
            { "max_value": 1.0, "model": load_json(files[1]) },
        ]},
        "weights": [],
    });
    let nam = NamModel::from_json_str(&container.to_string()).expect("parse container");
    let input = &load_samples("input.json")[..PROBE];
    for (i, file) in files.into_iter().enumerate() {
        let mut settled = Model::from_nam(&nam).expect("build container");
        select(&mut settled, i);
        let silence = settled.prewarm_samples();
        assert_eq!(silence, build(file).prewarm_samples(), "submodel {i}");
        let want = run(&mut settled, input);

        let mut by_hand = Model::from_nam_without_prewarm(&nam).expect("build container");
        select(&mut by_hand, i);
        run(&mut by_hand, &vec![0.0; silence]);
        assert_eq!(
            run(&mut by_hand, input),
            want,
            "container submodel {i} ({file}): without prewarm + {silence} samples of \
             silence != from_nam"
        );
    }
}

/// A settled chain stays where it is under more silence, and NAM Core's own count
/// does not get a chain there.
///
/// That count is the sum of what the children need for their own state, which is
/// `prewarm_samples()` less the chain's receptive field. After it the Linear behind
/// the WaveNet still holds the end of the WaveNet's startup transient. NAM Core
/// rounds the count up to a whole buffer, and settles only when that happens to be
/// long enough
/// (`a_realistic_chain_starts_settled_where_namcore_reset_with_a_2048_buffer_does_not`).
#[test]
fn a_sequential_is_settled_by_its_prewarm_length_and_not_by_namcores_count() {
    // The chains without an LSTM, whose state is exactly their recent input.
    for model_file in ["sequential_wavenet_linear.nam", "sequential_nested.nam"] {
        let input = load_samples("input.json");
        let mut settled = build(model_file);
        let silence = settled.prewarm_samples();
        let want = run(&mut settled, &input);

        let mut longer = build_without_prewarm(model_file);
        run(&mut longer, &vec![0.0; 3 * silence + 17]);
        assert_eq!(
            run(&mut longer, &input),
            want,
            "{model_file}: more silence moved a settled chain"
        );
    }

    let model_file = "sequential_wavenet_linear.nam";
    let input = load_samples("input.json");
    let want = run(&mut build(model_file), &input);
    let mut short = build_without_prewarm(model_file);
    let namcore_count = short.prewarm_samples() - short.receptive_field();
    run(&mut short, &vec![0.0; namcore_count]);
    let err = max_err(&run(&mut short, &input), &want);
    eprintln!(
        "{model_file}: {namcore_count} samples of silence leave the chain {err:.3e} off settled"
    );
    assert!(
        err > TOLERANCE,
        "{model_file}: NAM Core's count of silence alone unexpectedly settles the chain"
    );
}

/// The chain at the size a real one has: NAM's standard WaveNet, then a 6000-tap
/// impulse response.
const REALISTIC_CHAIN: &str = "sequential_standard_linear_long.nam";

/// The buffer the NAM plugin resets a model with when it loads one.
const PLUGIN_BUFFER: usize = 2048;

/// The reference for a chain is the settled chain, and for this one the two NAM
/// Core outputs tell the settled start from the other.
///
/// **Settled.** NAM Core reset with a buffer at least as long as the chain's
/// prewarm length. The harness resets with one buffer as long as its input, and the
/// 12288 samples it was given are more than the 10091 this chain needs, so NAM Core
/// pushed 12288 samples of silence. nam-rs matches that from the first sample. (So
/// does the Python trainer's forward pass, which pads the chain as a whole by its
/// receptive field: run on the trainer's `main`, outside this suite.)
///
/// **Reset with a 2048-sample buffer**, as the NAM plugin resets a model when it
/// loads one. NAM Core pushes its count of 4093 rounded up to 4096 samples of
/// silence, so the impulse response starts with the end of the WaveNet's startup
/// transient in its history. nam-rs, which starts settled, is outside the parity
/// bounds against that output.
///
/// A host that wants NAM Core's start can have it: build without prewarm, then push
/// silence for NAM Core's count (`prewarm_samples()` less `receptive_field()`)
/// rounded up to a whole number of its buffers. That reproduces the 2048-buffer
/// output within the bounds, and shows how long the two starts stay apart.
#[test]
fn a_realistic_chain_starts_settled_where_namcore_reset_with_a_2048_buffer_does_not() {
    let settled_want = load_samples("expected_sequential_standard_linear_long.json");
    let short_buffer_want =
        load_samples("expected_sequential_standard_linear_long_buffer_2048.json");
    assert_eq!(short_buffer_want.len(), PLUGIN_BUFFER);
    // The opening of the input: what the settled reference was kept for.
    let input = &load_samples("input_namcore_a2.json")[..settled_want.len()];

    let mut settled = build(REALISTIC_CHAIN);
    let namcore_count = settled.prewarm_samples() - settled.receptive_field();
    let pushed = namcore_count.div_ceil(PLUGIN_BUFFER) * PLUGIN_BUFFER;
    assert!(
        pushed < settled.prewarm_samples() - 1,
        "{pushed} samples would settle the chain"
    );

    // How many samples are more than 1e-4 apart, and the last of them.
    let over = |got: &[f32], want: &[f32]| -> (usize, Option<usize>) {
        let off = |(g, w): (&f32, &f32)| (g - w).abs() > 1e-4;
        (
            got.iter().zip(want).filter(|&pair| off(pair)).count(),
            got.iter().zip(want).rposition(off),
        )
    };

    // The settled start.
    let ours = run(&mut settled, input);
    let diff = common::assert_parity(REALISTIC_CHAIN, &ours, &settled_want);
    eprintln!("{REALISTIC_CHAIN}: from_nam vs settled NAM Core from sample 0: {diff}");
    assert!(
        diff.max_err <= TOLERANCE,
        "{REALISTIC_CHAIN}: from_nam max error {} > {TOLERANCE} (all samples)",
        diff.max_err
    );

    // Not NAM Core's start on the plugin's buffer.
    let diff = common::diff(&ours[..PLUGIN_BUFFER], &short_buffer_want);
    let (count, last) = over(&ours[..PLUGIN_BUFFER], &short_buffer_want);
    eprintln!(
        "{REALISTIC_CHAIN}: from_nam vs NAM Core reset with a {PLUGIN_BUFFER}-sample buffer, \
         first {PLUGIN_BUFFER} samples: {diff}; {count} samples over 1e-4, the last at {last:?}"
    );
    assert!(
        !diff.within_bounds(),
        "NAM Core now starts this chain settled on a {PLUGIN_BUFFER}-sample buffer: {diff}"
    );

    // That start, reproduced: zero-filled, then NAM Core's own count of silence in
    // whole buffers.
    let mut recipe = build_without_prewarm(REALISTIC_CHAIN);
    run(&mut recipe, &vec![0.0; pushed]);
    let reproduced = run(&mut recipe, input);
    let diff = common::assert_parity(
        "NAM Core's start, reproduced",
        &reproduced[..PLUGIN_BUFFER],
        &short_buffer_want,
    );
    eprintln!(
        "{REALISTIC_CHAIN}: without prewarm + {pushed} samples of silence vs NAM Core \
         reset with a {PLUGIN_BUFFER}-sample buffer: {diff}"
    );

    // How long the two starts stay apart: the reproduced one against NAM Core's
    // settled one. They come back together well inside the chain's receptive
    // field, once the startup transient has left the impulse response's history.
    let diff = common::diff(&reproduced, &settled_want);
    let (count, last) = over(&reproduced, &settled_want);
    eprintln!(
        "{REALISTIC_CHAIN}: NAM Core's {PLUGIN_BUFFER}-buffer start vs its settled one over \
         {} samples: {diff}; {count} samples over 1e-4, the last at {last:?}",
        input.len()
    );
    let last = last.expect("the two starts differ");
    assert!(
        (PLUGIN_BUFFER..input.len() - 256).contains(&last),
        "the two starts should differ past the first buffer and agree again before the \
         end of these {} samples, but the last sample over 1e-4 is {last}",
        input.len()
    );
}

/// A Sequential's receptive field is that of the chain as one filter: each child's
/// reach added up, plus the current sample. An LSTM child adds nothing.
#[test]
fn a_sequential_receptive_field_is_the_reach_of_the_whole_chain() {
    let rf = |file: &str| build(file).receptive_field();
    assert_eq!(rf("linear_short.nam"), 61);
    assert_eq!(rf("linear_short_bias.nam"), 64);
    assert_eq!(rf("reference_lstm.nam"), 0);

    assert_eq!(
        rf("sequential_wavenet_linear.nam"),
        (rf("reference.nam") - 1) + (61 - 1) + 1
    );
    assert_eq!(rf("sequential_lstm_linear.nam"), 64);
    assert_eq!(
        rf("sequential_three.nam"),
        (rf("reference.nam") - 1) + (64 - 1) + 1
    );
    // The container child runs its last submodel, `reference.nam`.
    assert_eq!(
        rf("sequential_nested.nam"),
        (rf("reference.nam") - 1) + (64 - 1) + (rf("leaky_wavenet.nam") - 1) + 1
    );
}

/// Sequential submodels in a container: each selection reproduces the NAM Core
/// oracle output of that chain run on its own, as a container's output is its active
/// submodel's. Every submodel is settled, as a chain, at load.
#[test]
fn a_container_of_sequential_submodels_matches_each_chains_oracle() {
    let submodels = [&SEQUENTIAL_CASES[3], &SEQUENTIAL_CASES[0]];
    let container = serde_json::json!({
        "version": "0.7.0",
        "architecture": "SlimmableContainer",
        "sample_rate": 48000,
        "config": { "submodels": [
            { "max_value": 0.5, "model": load_json(submodels[0].0) },
            { "max_value": 1.0, "model": load_json(submodels[1].0) },
        ]},
        "weights": [],
    });
    let nam = NamModel::from_json_str(&container.to_string()).expect("parse container");

    for (i, (model_file, input_file, expected_file)) in submodels.into_iter().enumerate() {
        let input = load_samples(input_file);
        let want = load_samples(expected_file);
        let mut model = Model::from_nam(&nam).expect("build container");
        select(&mut model, i);
        assert_eq!(
            model.prewarm_samples(),
            build(model_file).prewarm_samples(),
            "submodel {i}"
        );
        let got = run(&mut model, &input);
        let diff = common::assert_parity(
            &format!("container submodel {i} ({model_file})"),
            &got,
            &want,
        );
        assert!(diff.max_err <= TOLERANCE, "submodel {i}: {diff}");

        // And after other audio and a switch away and back with a reset.
        dirty(&mut model, &input, 2);
        let slim = model.as_slimmable_mut().expect("is slimmable");
        slim.select(1 - i);
        slim.select_and_reset(i);
        assert_eq!(run(&mut model, &input), got, "submodel {i} after a reset");
    }
}

/// torch's training forward pre-pads its input with zeros, which is the same thing as
/// settling against silence. A `from_nam` model therefore matches the torch fixtures
/// from sample 0 too, where `tests/parity.rs` has to skip the receptive field.
#[test]
fn from_nam_wavenet_matches_torch_reference_from_sample_zero() {
    for (model, input, expected) in [
        ("reference.nam", "input.json", "expected_output.json"),
        (
            "reference_standard.nam",
            "input_standard.json",
            "expected_output_standard.json",
        ),
        (
            "leaky_wavenet.nam",
            "input_leaky.json",
            "expected_output_leaky.json",
        ),
    ] {
        let err = default_err(model, input, expected);
        eprintln!("{model}: from_nam max err from sample 0 = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "{model}: from_nam max error {err} > {TOLERANCE} (all samples)"
        );
    }
}

/// A container comes back with EVERY submodel settled, not only the active one: a
/// real-time-safe `select` straight after `from_nam` lands on a submodel that already
/// matches its own prewarmed oracle from sample 0.
#[test]
fn from_nam_container_settles_every_submodel() {
    let input = load_samples("input_namcore_a2.json");
    for i in 0..2 {
        let mut model = build("namcore_a2.nam");
        select(&mut model, i);
        let got = run(&mut model, &input);
        let want = load_samples(&format!("expected_namcore_a2_{i}.json"));
        common::assert_parity(&format!("namcore_a2 submodel {i}"), &got, &want);
        let err = max_err(&got, &want);
        eprintln!("namcore_a2 submodel {i}: from_nam max err from sample 0 = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "namcore_a2 submodel {i}: from_nam max error {err} > {TOLERANCE} (all samples)"
        );
    }
}

/// `reset()` reproduces a freshly built model bit for bit, on every architecture and
/// on every submodel of a container, however much audio has gone through it.
#[test]
fn reset_reproduces_a_freshly_built_model() {
    for (model_file, input_file, submodels) in STATE_CASES {
        let input = load_samples(input_file);
        for i in 0..submodels {
            let mut fresh = build(model_file);
            select(&mut fresh, i);
            let want = run(&mut fresh, &input);

            let mut reused = build(model_file);
            dirty(&mut reused, &input, submodels);
            reused.reset();
            select(&mut reused, i);
            let got = run(&mut reused, &input);
            assert_eq!(
                got, want,
                "{model_file} submodel {i}: reset() != freshly built"
            );

            // And again: a second reset after more audio lands in the same place.
            dirty(&mut reused, &input, submodels);
            reused.reset();
            select(&mut reused, i);
            assert_eq!(
                run(&mut reused, &input),
                want,
                "{model_file} submodel {i}: second reset() != freshly built"
            );
        }
    }
}

/// `reset()` restores a cached copy of the settled state rather than pushing the
/// silence again. The result must be bit-identical to doing it the long way: back to
/// the zero-filled state, then `prewarm()`.
#[test]
fn reset_is_bit_identical_to_rerunning_prewarm() {
    for (model_file, input_file, submodels) in STATE_CASES {
        let input = load_samples(input_file);
        for i in 0..submodels {
            let mut cached = build(model_file);
            dirty(&mut cached, &input, submodels);
            cached.reset();
            select(&mut cached, i);

            let mut rerun = build(model_file);
            dirty(&mut rerun, &input, submodels);
            rerun.reset_without_prewarm();
            rerun.prewarm();
            select(&mut rerun, i);

            assert_eq!(
                run(&mut cached, &input),
                run(&mut rerun, &input),
                "{model_file} submodel {i}: reset() != reset_without_prewarm() + prewarm()"
            );
        }
    }
}

/// Calling `prewarm()` on an already settled model changes nothing, so a host that
/// pre-rolls silence itself (as every host of 0.4.1 had to) gets the same output as
/// before. Exact for a WaveNet, whose state depends only on its last
/// `prewarm_samples()` inputs. An LSTM has no finite memory, so more silence could
/// still move it by float noise; on these models it does not move at all.
#[test]
fn prewarm_on_a_settled_model_changes_nothing() {
    for (model_file, input_file, submodels) in STATE_CASES {
        let input = load_samples(input_file);
        let recurrent = model_file.contains("lstm")
            || model_file == "slimmable_container.nam"
            || model_file == "sequential_unsettled.nam";
        for i in 0..submodels {
            let mut plain = build(model_file);
            select(&mut plain, i);
            let want = run(&mut plain, &input);

            let mut again = build(model_file);
            again.prewarm();
            select(&mut again, i);
            let got = run(&mut again, &input);

            if recurrent {
                let err = max_err(&got, &want);
                eprintln!("{model_file} submodel {i}: extra prewarm moves the output by {err:.3e}");
                assert!(
                    err <= 1e-6,
                    "{model_file} submodel {i}: an extra prewarm moved the output by {err}"
                );
            } else {
                assert_eq!(
                    got, want,
                    "{model_file} submodel {i}: an extra prewarm changed the output"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The opt-out: the zero-filled starting state.
// ---------------------------------------------------------------------------

/// `from_nam_without_prewarm` matches NAM Core with prewarm switched off
/// (`NAM_ORACLE_ZERO_INIT=1`) from sample 0, and the default does not, so the two
/// constructors really are different starting states.
#[test]
fn without_prewarm_matches_the_zero_init_oracle_from_sample_zero() {
    for (model, input, expected) in [
        (
            "conv_head.nam",
            "input_conv_head.json",
            "expected_conv_head_zero_init.json",
        ),
        (
            "post_stack_head.nam",
            "input_post_stack_head.json",
            "expected_post_stack_head_zero_init.json",
        ),
        (
            "lstm_unsettled.nam",
            "input_lstm.json",
            "expected_lstm_unsettled_zero_init.json",
        ),
        // A chain with prewarm off: every child starts zero-filled.
        (
            "sequential_wavenet_linear.nam",
            "input.json",
            "expected_sequential_wavenet_linear_zero_init.json",
        ),
        (
            "sequential_unsettled.nam",
            "input_lstm.json",
            "expected_sequential_unsettled_zero_init.json",
        ),
    ] {
        let input = load_samples(input);
        let want = load_samples(expected);

        let mut cold = build_without_prewarm(model);
        let got = run(&mut cold, &input);
        common::assert_parity(model, &got, &want);
        let err = max_err(&got, &want);
        eprintln!("{model}: without prewarm vs zero-init oracle, max err = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "{model}: from_nam_without_prewarm max error {err} > {TOLERANCE} (all samples)"
        );

        // reset_without_prewarm returns to that state, also on a default-built model.
        run(&mut cold, &input);
        cold.reset_without_prewarm();
        let err = max_err(&run(&mut cold, &input), &want);
        assert!(
            err <= TOLERANCE,
            "{model}: reset_without_prewarm max error {err} > {TOLERANCE} (all samples)"
        );
        let mut settled = build(model);
        settled.reset_without_prewarm();
        let err = max_err(&run(&mut settled, &input), &want);
        assert!(
            err <= TOLERANCE,
            "{model}: from_nam + reset_without_prewarm max error {err} > {TOLERANCE}"
        );

        // The default is a different starting state.
        let warm_err = max_err(&run(&mut build(model), &input), &want);
        assert!(
            warm_err > TOLERANCE,
            "{model}: the default unexpectedly matches the zero-init oracle ({warm_err})"
        );
    }
}

/// The opt-out is exactly this crate's behaviour through 0.4.1. `WaveNet::new` and
/// `Lstm::new` are the constructors `from_nam` used to wrap and are unchanged, so a
/// model from `from_nam_without_prewarm`, or after `reset_without_prewarm`, must
/// reproduce them bit for bit.
#[test]
fn without_prewarm_is_bit_identical_to_the_raw_constructors() {
    for (model_file, input_file) in [
        ("reference_standard.nam", "input_standard.json"),
        (
            "wavenet_condition_dsp.nam",
            "input_condition_dsp_multi.json",
        ),
        ("condition_dsp_lstm.nam", "input_lstm.json"),
        ("reference_lstm_standard.nam", "input_lstm_standard.json"),
        ("lstm_unsettled.nam", "input_lstm.json"),
    ] {
        let nam = parse(model_file);
        let input = load_samples(input_file);

        let mut want = input.clone();
        if nam.architecture == "LSTM" {
            Lstm::new(&nam)
                .expect("build lstm")
                .process_buffer(&mut want);
        } else {
            WaveNet::new(&nam)
                .expect("build wavenet")
                .process_buffer(&mut want);
        }

        let mut cold = build_without_prewarm(model_file);
        assert_eq!(
            run(&mut cold, &input),
            want,
            "{model_file}: from_nam_without_prewarm != raw constructor"
        );

        run(&mut cold, &input);
        cold.reset_without_prewarm();
        assert_eq!(
            run(&mut cold, &input),
            want,
            "{model_file}: reset_without_prewarm != raw constructor"
        );

        let mut settled = build(model_file);
        run(&mut settled, &input);
        settled.reset_without_prewarm();
        assert_eq!(
            run(&mut settled, &input),
            want,
            "{model_file}: from_nam + reset_without_prewarm != raw constructor"
        );
    }
}

/// The two resets do not depend on how the model was built: `reset()` always gives
/// the settled state, also on a model that started without prewarm.
#[test]
fn reset_settles_a_model_built_without_prewarm() {
    for (model_file, input_file, submodels) in STATE_CASES {
        let input = load_samples(input_file);
        for i in 0..submodels {
            let mut fresh = build(model_file);
            select(&mut fresh, i);
            let want = run(&mut fresh, &input);

            let mut cold = build_without_prewarm(model_file);
            dirty(&mut cold, &input, submodels);
            cold.reset();
            select(&mut cold, i);
            assert_eq!(
                run(&mut cold, &input),
                want,
                "{model_file} submodel {i}: reset() on a without-prewarm model is not settled"
            );
        }
    }
}

/// A raw `WaveNet::new` / `Lstm::new` is not settled, and its own `prewarm()` gets it
/// to the same place `Model::from_nam` starts from.
#[test]
fn raw_constructors_plus_prewarm_equal_from_nam() {
    for (model_file, input_file) in [
        ("reference_standard.nam", "input_standard.json"),
        ("lstm_unsettled.nam", "input_lstm.json"),
    ] {
        let nam = parse(model_file);
        let input = load_samples(input_file);
        let want = run(&mut build(model_file), &input);

        let mut got = input.clone();
        if nam.architecture == "LSTM" {
            let mut raw = Lstm::new(&nam).expect("build lstm");
            raw.prewarm();
            raw.process_buffer(&mut got);
        } else {
            let mut raw = WaveNet::new(&nam).expect("build wavenet");
            raw.prewarm();
            raw.process_buffer(&mut got);
        }
        assert_eq!(got, want, "{model_file}: raw + prewarm() != from_nam");
    }
}

// ---------------------------------------------------------------------------
// The prewarm length.
// ---------------------------------------------------------------------------

/// Where `prewarm_samples()` is knowingly not NAM Core's `GetPrewarmSamples()`, as
/// (key in `prewarm_samples.json`, what this crate reports).
///
/// An LSTM whose file states no `sample_rate`: NAM Core reports 1, and pushes one
/// buffer of the host's size, which settles the model only if that buffer is long
/// enough. This crate reports, and pushes, the half second it gives a 48 kHz file.
/// See `namcore_pushes_one_host_buffer_through_an_lstm_stating_no_sample_rate`.
///
/// A Sequential: NAM Core reports the sum of what its children need for their own
/// state, and pushes that rounded up to a whole buffer of the host's size. That
/// settles the chain only if the buffer is long enough, because a child behind
/// another rests against that one's output, and its history has to fill with it.
/// This crate reports, and pushes, what does settle the chain: the same sum plus the
/// chain's receptive field. NAM Core's figure is each of these less that receptive
/// field, which `prewarm_samples_match_namcore` checks: it is what a host needs to
/// reproduce NAM Core's start, and what a chain nested in a chain is counted as. See
/// `a_realistic_chain_starts_settled_where_namcore_reset_with_a_2048_buffer_does_not`.
const PREWARM_LENGTH_DIFFERENCES: [(&str, usize); 7] = [
    ("lstm_unsettled_no_rate.nam", 24_000),
    // 23 for the WaveNet, and a receptive field of 22 + 60 + 1.
    ("sequential_wavenet_linear.nam", 23 + 83),
    // 24000 for the LSTM, and the Linear's 64 taps.
    ("sequential_lstm_linear.nam", 24_000 + 64),
    // 23 and 24000, and a receptive field of 22 + 63 + 1.
    ("sequential_three.nam", 24_023 + 86),
    ("sequential_unsettled.nam", 24_000 + 64),
    // 23 and 36 for the two WaveNets, and a receptive field of 22 + 63 + 35 + 1.
    ("sequential_nested.nam", 59 + 121),
    // 4093 for the WaveNet, and a receptive field of 4092 + 5999 + 1.
    ("sequential_standard_linear_long.nam", 4_093 + 10_092),
];

/// `prewarm_samples()` equals NAMCore's `GetPrewarmSamples()` for every fixture model,
/// and for each container submodel once selected, but for the differences listed in
/// `PREWARM_LENGTH_DIFFERENCES`.
#[test]
fn prewarm_samples_match_namcore() {
    let raw = std::fs::read_to_string(fixture("prewarm_samples.json"))
        .expect("prewarm_samples.json (see tests/fixtures/make_prewarm_fixtures.py)");
    let counts: BTreeMap<String, usize> = serde_json::from_str(&raw).expect("parse counts");
    assert!(!counts.is_empty());

    for (key, ours) in PREWARM_LENGTH_DIFFERENCES {
        let namcore = *counts
            .get(key)
            .unwrap_or_else(|| panic!("{key}: listed as a difference, not in the fixture"));
        assert_ne!(
            namcore, ours,
            "{key}: NAM Core now reports the same count, so the exception can go"
        );
        let model = build(key);
        assert_eq!(
            model.prewarm_samples(),
            ours,
            "{key}: prewarm_samples() (NAM Core reports {namcore})"
        );
        if matches!(model, Model::Sequential(_)) {
            assert_eq!(
                ours - model.receptive_field(),
                namcore,
                "{key}: prewarm_samples() less receptive_field() is NAM Core's count"
            );
        }
    }

    for (key, &want) in &counts {
        if PREWARM_LENGTH_DIFFERENCES.iter().any(|(k, _)| k == key) {
            continue;
        }
        let (file, submodel) = match key.split_once('#') {
            Some((file, index)) => (file, Some(index.parse::<usize>().expect("submodel index"))),
            None => (key.as_str(), None),
        };
        let mut model = build(file);
        if let Some(index) = submodel {
            select(&mut model, index);
        }
        assert_eq!(
            model.prewarm_samples(),
            want,
            "{key}: prewarm_samples() disagrees with NAMCore"
        );
    }
}

/// The LSTM prewarm length is half a second at the file's own sample rate.
#[test]
fn lstm_prewarm_samples_track_the_files_sample_rate() {
    let mut nam = parse("reference_lstm.nam");

    for (rate, want) in [(48_000.0, 24_000), (44_100.0, 22_050), (96_000.0, 48_000)] {
        nam.sample_rate = Some(rate);
        let model = Model::from_nam(&nam).expect("build lstm");
        assert_eq!(model.prewarm_samples(), want, "sample_rate {rate}");
    }

    // No `sample_rate` in the file: nam-rs assumes 48 kHz everywhere, here included.
    nam.sample_rate = None;
    let model = Model::from_nam(&nam).expect("build lstm");
    assert_eq!(model.expected_sample_rate(), 48_000.0);
    assert_eq!(model.prewarm_samples(), 24_000);

    // `-1` is NAM Core's value for a rate it does not know, so a file that states it
    // states no rate: the same half second.
    nam.sample_rate = Some(-1.0);
    let model = Model::from_nam(&nam).expect("build lstm");
    assert_eq!(model.prewarm_samples(), 24_000);
}

/// A nonsensical sample rate must not make `from_nam` (which now prewarms) hang, or
/// skip the prewarm: the count stays within a sane range.
#[test]
fn lstm_prewarm_samples_are_bounded_for_nonsense_sample_rates() {
    let mut nam = parse("reference_lstm.nam");

    for rate in [0.0, -48_000.0, f64::NAN, f64::NEG_INFINITY] {
        nam.sample_rate = Some(rate);
        let model = Model::from_nam(&nam).expect("build lstm");
        assert_eq!(model.prewarm_samples(), 1, "sample_rate {rate}");
    }
    for rate in [1e12, f64::INFINITY, f64::MAX] {
        nam.sample_rate = Some(rate);
        let model = Model::from_nam(&nam).expect("build lstm (terminates)");
        let n = model.prewarm_samples();
        assert!(
            (1..=1_000_000).contains(&n),
            "sample_rate {rate}: prewarm_samples {n} is not bounded"
        );
    }
}

// ---------------------------------------------------------------------------
// Live oracle, real captures (local only).
// ---------------------------------------------------------------------------

/// Run the NAMCore oracle binary on `model`: prewarmed (its default), or with prewarm
/// off. `None` when the binary is not built.
fn run_oracle(model: &Path, signal: &[f32], zero_init: bool) -> Option<Vec<f32>> {
    use std::process::Command;

    let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/build/oracle");
    if !oracle.exists() {
        return None;
    }
    let stem = model
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let scratch = std::env::temp_dir().join(format!(
        "nam_rs_prewarm_{}_{stem}_{zero_init}",
        std::process::id()
    ));
    std::fs::create_dir_all(&scratch).unwrap();
    let in_path = scratch.join("in.json");
    let out_path = scratch.join("out.json");
    std::fs::write(&in_path, serde_json::to_string(signal).unwrap()).unwrap();
    let mut command = Command::new(&oracle);
    command.arg(model).arg(&in_path).arg(&out_path);
    if zero_init {
        command.env("NAM_ORACLE_ZERO_INIT", "1");
    } else {
        command.env_remove("NAM_ORACLE_ZERO_INIT");
    }
    let status = command.status().unwrap();
    assert!(status.success(), "oracle failed on {model:?}");
    let want = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    std::fs::remove_dir_all(&scratch).ok();
    Some(want)
}

/// Real captures (gitignored) against the live NAMCore oracle from sample 0: the
/// default against the prewarmed oracle, the opt-out against the oracle with prewarm
/// off. Held to the parity bounds (`tests/common/mod.rs`): a plain `1e-5` per sample
/// does not hold for every real model (issue #73). Skips when the oracle binary or
/// the captures are absent (e.g. CI).
#[test]
fn real_a2_captures_match_namcore_oracle_from_sample_zero() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples");
    let Ok(entries) = std::fs::read_dir(&examples) else {
        eprintln!("skip: no tests/examples dir");
        return;
    };

    let signal: Vec<f32> = (0..8192)
        .map(|i| (i as f32 * 0.019).sin() * 0.5 + (i as f32 * 0.0031).sin() * 0.2)
        .collect();

    // Every capture runs before anything is asserted, so one failure does not hide
    // the others.
    let mut failures = Vec::new();
    let (mut worst_err, mut worst_esr) = (0.0_f32, 0.0_f64);
    let mut checked = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("nam") {
            continue;
        }
        let name = path.file_name().unwrap().to_owned();
        let (Some(prewarmed), Some(zero_init)) = (
            run_oracle(&path, &signal, false),
            run_oracle(&path, &signal, true),
        ) else {
            eprintln!("skip: oracle binary not built");
            return;
        };
        let json = std::fs::read_to_string(&path).unwrap();
        let nam = NamModel::from_json_str(&json).unwrap();

        let mut model =
            Model::from_nam(&nam).unwrap_or_else(|e| panic!("{name:?}: build failed {e:?}"));
        let diff = common::diff(&run(&mut model, &signal), &prewarmed);
        eprintln!("{name:?}: from_nam vs prewarmed oracle, from sample 0: {diff}");
        if !diff.within_bounds() {
            failures.push(format!("{name:?}: from_nam: {diff}"));
        }
        worst_err = worst_err.max(diff.max_err);
        worst_esr = worst_esr.max(diff.esr);

        let mut cold = Model::from_nam_without_prewarm(&nam).unwrap();
        let diff = common::diff(&run(&mut cold, &signal), &zero_init);
        eprintln!("{name:?}: without prewarm vs zero-init oracle, from sample 0: {diff}");
        if !diff.within_bounds() {
            failures.push(format!("{name:?}: from_nam_without_prewarm: {diff}"));
        }
        checked += 1;
    }
    eprintln!(
        "real capture parity from sample 0: checked {checked} file(s); against the \
         prewarmed oracle the worst max err is {worst_err:.2e} and the worst ESR \
         {worst_esr:.2e}"
    );
    assert!(
        failures.is_empty(),
        "{} of {checked} real captures outside the parity bounds:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// NAM Core prewarms a Sequential for the sum of its children's prewarm lengths,
/// rounded up to a whole buffer, and the harness makes the buffer as long as the
/// input. So a short input shows what a host with a short buffer gets: for
/// `sequential_wavenet_linear.nam` 32 samples cover the WaveNet's 23 but not the 60
/// samples of history the Linear behind it then needs, and NAM Core's opening
/// samples are not the ones it gives with a long buffer.
///
/// nam-rs has one start, the settled one, which is NAM Core's whenever its buffer is
/// long enough. This pins the difference, so that a NAM Core that starts settled on
/// any buffer shows up here when the pin moves. Skips when the oracle binary is not
/// built (e.g. CI).
#[test]
fn namcore_starts_a_sequential_short_of_settled_on_a_short_buffer() {
    let (model_file, input_file, expected_file) = SEQUENTIAL_CASES[0];
    let input = load_samples(input_file);
    let model = build(model_file);
    // Longer than NAM Core's count, shorter than what the chain needs.
    let short = 32;
    assert!(model.prewarm_samples() - model.receptive_field() <= short);
    assert!(short < model.prewarm_samples() - 1);

    let path = fixture(model_file);
    let (Some(short_buffer), Some(long_buffer)) = (
        run_oracle(&path, &input[..short], false),
        run_oracle(&path, &input, false),
    ) else {
        eprintln!("skip: oracle binary not built");
        return;
    };
    assert_eq!(long_buffer, load_samples(expected_file), "the fixture");

    let ours = run(&mut build(model_file), &input[..short]);
    let settled = common::assert_parity("long buffer", &ours, &long_buffer[..short]);
    let unsettled = common::diff(&ours, &short_buffer);
    eprintln!(
        "{model_file}, first {short} samples: against NAM Core with a long buffer \
         {settled}; with a {short}-sample buffer {unsettled}"
    );
    assert!(
        unsettled.max_err > TOLERANCE,
        "NAM Core now starts this chain settled on a {short}-sample buffer: {unsettled}"
    );
}
