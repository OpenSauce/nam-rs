//! Prewarm harness: after `Model::prewarm`, nam-rs MUST equal a prewarmed reference
//! from the very first sample.
//!
//! `tests/parity.rs` compares steady state only: it skips the receptive field, because
//! a fresh nam-rs model starts from zero-filled history while every reference settles
//! against silence first (NAM Core's `Reset()` prewarms; torch's forward pre-pads with
//! zeros). `Model::prewarm` closes that gap, so here nothing is skipped.
//!
//! Expected numbers come from the references, never hand-authored: the prewarmed
//! NAMCore oracle outputs already committed for the steady-state tests, the torch
//! outputs, and `prewarm_samples.json` / `expected_lstm*_prewarmed.json` from
//! `tests/fixtures/make_prewarm_fixtures.py`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use nam_rs::{Model, NamModel};

/// Same tolerance as the parity contract.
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

fn build(model_file: &str) -> Model {
    let json = std::fs::read_to_string(fixture(model_file))
        .unwrap_or_else(|e| panic!("missing fixture {model_file}: {e}"));
    let model = NamModel::from_json_str(&json).expect("parse model");
    Model::from_nam(&model).expect("build model")
}

/// Largest absolute difference over EVERY sample: no receptive-field skip.
fn max_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, f32::max)
}

/// Build, prewarm, run `input_file`, and compare the whole output to `expected_file`.
fn prewarmed_err(model_file: &str, input_file: &str, expected_file: &str) -> f32 {
    let mut model = build(model_file);
    model.prewarm();
    let mut signal = load_samples(input_file);
    model.process_buffer(&mut signal);
    max_err(&signal, &load_samples(expected_file))
}

/// The committed NAMCore oracle outputs are prewarmed runs. Without `prewarm` nam-rs
/// only matches them after the receptive field; with it, from sample 0.
#[test]
fn prewarmed_wavenet_matches_namcore_oracle_from_sample_zero() {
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
        let err = prewarmed_err(model, input, expected);
        eprintln!("{model}: prewarmed max err from sample 0 = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "{model}: prewarmed max error {err} > {TOLERANCE} (all samples)"
        );
    }
}

/// The same fixtures, NOT prewarmed, must differ from the oracle inside the receptive
/// field. This pins that the test above is exercising `prewarm` and not passing
/// trivially.
#[test]
fn unprewarmed_wavenet_differs_from_the_prewarmed_oracle_at_the_start() {
    let mut model = build("post_stack_head.nam");
    let mut signal = load_samples("input_post_stack_head.json");
    model.process_buffer(&mut signal);
    let err = max_err(&signal, &load_samples("expected_post_stack_head.json"));
    assert!(
        err > TOLERANCE,
        "expected a startup transient without prewarm, got max error {err}"
    );
}

/// LSTM, prewarmed, against the prewarmed NAMCore oracle. NAMCore pushes its half
/// second of silence in whole buffers, so it actually pushes a little more than
/// `GetPrewarmSamples()`; the state has settled by then, so the outputs agree.
///
/// The trainer exports an initial state that is already settled, so on the two stock
/// fixtures prewarm is close to a no-op and they match either way. `lstm_unsettled.nam`
/// starts away from the settled state: it is far off without prewarm, and it is the
/// case that shows prewarm working.
#[test]
fn prewarmed_lstm_matches_namcore_oracle_from_sample_zero() {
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
        let err = prewarmed_err(model, input, expected);
        eprintln!("{model}: prewarmed max err from sample 0 = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "{model}: prewarmed max error {err} > {TOLERANCE} (all samples)"
        );

        let mut cold = build(model);
        let mut signal = load_samples(input);
        cold.process_buffer(&mut signal);
        let cold_err = max_err(&signal, &load_samples(expected));
        eprintln!("{model}: without prewarm, max err from sample 0 = {cold_err:.3e}");
        if !starts_settled {
            assert!(
                cold_err > 100.0 * TOLERANCE,
                "{model}: expected a startup transient without prewarm, got {cold_err}"
            );
        }
    }
}

/// A WaveNet conditioned by an LSTM: the one case where the prewarm length is longer
/// than the receptive field, because NAM Core gives the nested LSTM its half second.
/// (The exact count is pinned against NAMCore in `prewarm_samples_match_namcore`.)
#[test]
fn prewarmed_lstm_conditioned_wavenet_matches_namcore_oracle_from_sample_zero() {
    let model = build("condition_dsp_lstm.nam");
    assert!(
        model.prewarm_samples() > model.receptive_field(),
        "prewarm_samples {} should exceed receptive_field {}",
        model.prewarm_samples(),
        model.receptive_field()
    );

    let err = prewarmed_err(
        "condition_dsp_lstm.nam",
        "input_lstm.json",
        "expected_condition_dsp_lstm_prewarmed.json",
    );
    eprintln!("condition_dsp_lstm.nam: prewarmed max err from sample 0 = {err:.3e}");
    assert!(
        err <= TOLERANCE,
        "condition_dsp_lstm.nam: prewarmed max error {err} > {TOLERANCE} (all samples)"
    );
}

/// torch's training forward pre-pads its input with zeros, which is the same thing as
/// settling against silence. A prewarmed nam-rs therefore matches the torch fixtures
/// from sample 0 too, where the steady-state tests have to skip the receptive field.
#[test]
fn prewarmed_wavenet_matches_torch_reference_from_sample_zero() {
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
        let err = prewarmed_err(model, input, expected);
        eprintln!("{model}: prewarmed max err from sample 0 = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "{model}: prewarmed max error {err} > {TOLERANCE} (all samples)"
        );
    }
}

/// A container prewarms EVERY submodel, not only the active one: one `prewarm()` call
/// on the freshly built container (active = the last submodel), then a real-time-safe
/// `select`, and the newly selected submodel already matches its own prewarmed oracle
/// from sample 0.
#[test]
fn prewarmed_container_matches_namcore_oracle_on_every_submodel() {
    let input = load_samples("input_namcore_a2.json");
    for i in 0..2 {
        let mut model = build("namcore_a2.nam");
        model.prewarm();
        model.as_slimmable_mut().expect("is slimmable").select(i);
        let mut signal = input.clone();
        model.process_buffer(&mut signal);
        let err = max_err(
            &signal,
            &load_samples(&format!("expected_namcore_a2_{i}.json")),
        );
        eprintln!("namcore_a2 submodel {i}: prewarmed max err from sample 0 = {err:.3e}");
        assert!(
            err <= TOLERANCE,
            "namcore_a2 submodel {i}: prewarmed max error {err} > {TOLERANCE} (all samples)"
        );
    }
}

/// `prewarm_samples()` equals NAMCore's `GetPrewarmSamples()` for every fixture model,
/// and for each container submodel once selected.
#[test]
fn prewarm_samples_match_namcore() {
    let raw = std::fs::read_to_string(fixture("prewarm_samples.json"))
        .expect("prewarm_samples.json (see tests/fixtures/make_prewarm_fixtures.py)");
    let counts: BTreeMap<String, usize> = serde_json::from_str(&raw).expect("parse counts");
    assert!(!counts.is_empty());

    for (key, &want) in &counts {
        let (file, submodel) = match key.split_once('#') {
            Some((file, index)) => (file, Some(index.parse::<usize>().expect("submodel index"))),
            None => (key.as_str(), None),
        };
        let mut model = build(file);
        if let Some(index) = submodel {
            model
                .as_slimmable_mut()
                .expect("is slimmable")
                .select(index);
        }
        assert_eq!(
            model.prewarm_samples(),
            want,
            "{key}: prewarm_samples() disagrees with NAMCore"
        );
    }
}

/// Once settled, prewarming again changes nothing for a WaveNet: its state depends
/// only on the last `prewarm_samples()` inputs, and those are silence either way.
#[test]
fn prewarm_is_idempotent_once_settled() {
    for (model_file, input_file) in [
        ("reference_standard.nam", "input_standard.json"),
        (
            "wavenet_condition_dsp.nam",
            "input_condition_dsp_multi.json",
        ),
        ("namcore_a2.nam", "input_namcore_a2.json"),
    ] {
        let input = load_samples(input_file);

        let mut once = build(model_file);
        once.prewarm();
        let mut a = input.clone();
        once.process_buffer(&mut a);

        let mut twice = build(model_file);
        twice.prewarm();
        twice.prewarm();
        let mut b = input.clone();
        twice.process_buffer(&mut b);

        assert_eq!(a, b, "{model_file}: a second prewarm changed the output");
    }
}

/// An LSTM has no finite memory, so a second half second of silence can still move it,
/// but only by float noise: half a second is enough to settle these models.
#[test]
fn lstm_prewarm_is_settled_after_one_call() {
    for (model_file, input_file) in [
        ("reference_lstm.nam", "input_lstm.json"),
        ("reference_lstm_standard.nam", "input_lstm_standard.json"),
        ("lstm_unsettled.nam", "input_lstm.json"),
    ] {
        let input = load_samples(input_file);

        let mut once = build(model_file);
        once.prewarm();
        let mut a = input.clone();
        once.process_buffer(&mut a);

        let mut twice = build(model_file);
        twice.prewarm();
        twice.prewarm();
        let mut b = input.clone();
        twice.process_buffer(&mut b);

        let err = max_err(&a, &b);
        eprintln!("{model_file}: second prewarm moves the output by {err:.3e}");
        assert!(
            err <= 1e-6,
            "{model_file}: a second prewarm moved the output by {err}"
        );
    }
}

/// `reset()` then `prewarm()` reproduces a freshly built and prewarmed model bit for
/// bit, on every architecture and on every submodel of a container.
#[test]
fn reset_then_prewarm_equals_fresh_then_prewarm() {
    for (model_file, input_file, submodels) in [
        ("reference_standard.nam", "input_standard.json", 1),
        (
            "wavenet_condition_dsp.nam",
            "input_condition_dsp_multi.json",
            1,
        ),
        ("reference_lstm_standard.nam", "input_lstm_standard.json", 1),
        ("slimmable_container.nam", "input_slim.json", 3),
    ] {
        let input = load_samples(input_file);
        for i in 0..submodels {
            let select = |m: &mut Model| {
                if let Some(s) = m.as_slimmable_mut() {
                    s.select(i);
                }
            };

            let mut fresh = build(model_file);
            fresh.prewarm();
            select(&mut fresh);
            let mut want = input.clone();
            fresh.process_buffer(&mut want);

            // Dirty every submodel with audio, then reset + prewarm.
            let mut reused = build(model_file);
            for j in 0..submodels {
                if let Some(s) = reused.as_slimmable_mut() {
                    s.select(j);
                }
                let mut dirt = input.clone();
                reused.process_buffer(&mut dirt);
            }
            reused.reset();
            reused.prewarm();
            select(&mut reused);
            let mut got = input.clone();
            reused.process_buffer(&mut got);

            assert_eq!(
                got, want,
                "{model_file} submodel {i}: reset + prewarm != fresh + prewarm"
            );
        }
    }
}

/// The LSTM prewarm length is half a second at the file's own sample rate.
#[test]
fn lstm_prewarm_samples_track_the_files_sample_rate() {
    let json = std::fs::read_to_string(fixture("reference_lstm.nam")).expect("read lstm");
    let mut nam = NamModel::from_json_str(&json).expect("parse lstm");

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
}

/// A nonsensical sample rate must not turn `prewarm()` into an endless loop or a
/// no-op: the count stays within a sane range.
#[test]
fn lstm_prewarm_samples_are_bounded_for_nonsense_sample_rates() {
    let json = std::fs::read_to_string(fixture("reference_lstm.nam")).expect("read lstm");
    let mut nam = NamModel::from_json_str(&json).expect("parse lstm");

    for rate in [0.0, -48_000.0, f64::NAN, f64::NEG_INFINITY] {
        nam.sample_rate = Some(rate);
        let model = Model::from_nam(&nam).expect("build lstm");
        assert_eq!(model.prewarm_samples(), 1, "sample_rate {rate}");
    }
    for rate in [1e12, f64::INFINITY, f64::MAX] {
        nam.sample_rate = Some(rate);
        let mut model = Model::from_nam(&nam).expect("build lstm");
        let n = model.prewarm_samples();
        assert!(
            (1..=1_000_000).contains(&n),
            "sample_rate {rate}: prewarm_samples {n} is not bounded"
        );
        model.prewarm(); // terminates
    }
}

/// Run the NAMCore oracle binary on `model`, prewarmed (its default). `None` when the
/// binary is not built.
fn run_oracle(model: &Path, signal: &[f32]) -> Option<Vec<f32>> {
    use std::process::Command;

    let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/build/oracle");
    if !oracle.exists() {
        return None;
    }
    let stem = model
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let scratch =
        std::env::temp_dir().join(format!("nam_rs_prewarm_{}_{stem}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let in_path = scratch.join("in.json");
    let out_path = scratch.join("out.json");
    std::fs::write(&in_path, serde_json::to_string(signal).unwrap()).unwrap();
    let status = Command::new(&oracle)
        .arg(model)
        .arg(&in_path)
        .arg(&out_path)
        .env_remove("NAM_ORACLE_ZERO_INIT")
        .status()
        .unwrap();
    assert!(status.success(), "oracle failed on {model:?}");
    let want = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    std::fs::remove_dir_all(&scratch).ok();
    Some(want)
}

/// Real A2 captures (gitignored), prewarmed, against the live NAMCore oracle from
/// sample 0. Skips when the oracle binary or the captures are absent (e.g. CI).
#[test]
fn prewarmed_real_a2_captures_match_namcore_oracle_from_sample_zero() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples");
    let Ok(entries) = std::fs::read_dir(&examples) else {
        eprintln!("skip: no tests/examples dir");
        return;
    };

    let signal: Vec<f32> = (0..8192)
        .map(|i| (i as f32 * 0.019).sin() * 0.5 + (i as f32 * 0.0031).sin() * 0.2)
        .collect();

    let mut checked = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("nam") {
            continue;
        }
        let Some(want) = run_oracle(&path, &signal) else {
            eprintln!("skip: oracle binary not built");
            return;
        };
        let json = std::fs::read_to_string(&path).unwrap();
        let nam = NamModel::from_json_str(&json).unwrap();
        let mut model = Model::from_nam(&nam)
            .unwrap_or_else(|e| panic!("{:?}: build failed {e:?}", path.file_name().unwrap()));
        model.prewarm();
        let mut got = signal.clone();
        model.process_buffer(&mut got);

        let err = max_err(&got, &want);
        eprintln!(
            "{:?}: prewarmed max err from sample 0 = {err:.2e}",
            path.file_name().unwrap()
        );
        assert!(
            err <= TOLERANCE,
            "{:?}: prewarmed max error {err} > {TOLERANCE} (all samples)",
            path.file_name().unwrap()
        );
        checked += 1;
    }
    eprintln!("prewarmed real A2 capture parity: checked {checked} file(s)");
}
