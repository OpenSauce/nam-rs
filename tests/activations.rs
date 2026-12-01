//! Parity for the activations beyond Tanh, ReLU, Sigmoid and LeakyReLU: Hardtanh,
//! Softsign, SiLU, Hardswish and Fasttanh.
//!
//! Every expected number is NAM Core's, from the oracle
//! (`tests/fixtures/make_activation_fixtures.py`). Each activation is held to it
//! twice: as a curve, through a model that computes nothing else, and inside
//! WaveNets that use all five as primary and as gate activations and in the
//! post-stack head. Both the block path (`process_buffer`) and the per-sample path
//! (`process_sample`) are compared, since they reach an activation through different
//! code. Everything is compared from the first sample.

use std::path::{Path, PathBuf};

use nam_rs::{Error, Model, NamModel};

mod common;

/// The five activations, as a `.nam` file names them and as their fixtures do.
const ACTIVATIONS: [(&str, &str); 5] = [
    ("Hardtanh", "hardtanh"),
    ("Softsign", "softsign"),
    ("SiLU", "silu"),
    ("Hardswish", "hardswish"),
    ("Fasttanh", "fasttanh"),
];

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

fn load_json(name: &str) -> serde_json::Value {
    let raw = std::fs::read_to_string(fixture(name))
        .unwrap_or_else(|e| panic!("missing fixture {name}: {e}"));
    serde_json::from_str(&raw).expect("fixture model must be JSON")
}

fn build(name: &str) -> Model {
    let raw = std::fs::read_to_string(fixture(name))
        .unwrap_or_else(|e| panic!("missing fixture {name}: {e}"));
    let nam = NamModel::from_json_str(&raw).expect("parse model");
    Model::from_nam(&nam).unwrap_or_else(|e| panic!("{name} must build: {e}"))
}

/// The model's output for `input` through the block path, in uneven blocks so that
/// block boundaries fall mid-signal.
fn run_blocks(name: &str, input: &[f32]) -> Vec<f32> {
    let mut model = build(name);
    let mut out = input.to_vec();
    for block in out.chunks_mut(187) {
        model.process_buffer(block);
    }
    out
}

/// The model's output for `input` through the per-sample path.
fn run_samples(name: &str, input: &[f32]) -> Vec<f32> {
    let mut model = build(name);
    input.iter().map(|&x| model.process_sample(x)).collect()
}

/// Hold both paths of `model` to the parity bounds against `expected`, from the
/// first sample. Returns the larger of the two worst sample errors.
fn assert_both_paths(model: &str, input: &str, expected: &str) -> f32 {
    let input = load_samples(input);
    let want = load_samples(expected);
    let blocks = common::assert_parity(
        &format!("{model}, process_buffer"),
        &run_blocks(model, &input),
        &want,
    );
    let samples = common::assert_parity(
        &format!("{model}, process_sample"),
        &run_samples(model, &input),
        &want,
    );
    eprintln!("{model}: process_buffer {blocks}; process_sample {samples}");
    blocks.max_err.max(samples.max_err)
}

/// `activation_<name>.nam` is wired to output the activation of its input and
/// nothing else, and the input is a sweep of `[-8, 8]`, so the expected output is NAM
/// Core's curve for that activation. This is what ties each name in a file to the
/// right function: a model given another of the activations is off here by far more
/// than the bounds.
///
/// The parity bounds are loose for a single function evaluation, so the worst
/// sample is also held to `5e-6`. SiLU sets that figure: it goes through this
/// crate's sigmoid, which is within `3e-7` of exact, times an `x` of up to 8. The
/// other four come out equal to NAM Core's values, and the unit tests in
/// `src/wavenet/activation.rs` hold them to that, which is what catches an error
/// in the last digits of a coefficient.
#[test]
fn each_activation_reproduces_namcore_curve() {
    for (name, stem) in ACTIVATIONS {
        let model = format!("activation_{stem}.nam");
        let config = &load_json(&model)["config"];
        assert_eq!(config["layers"][0]["activation"], name, "{model}");
        let worst = assert_both_paths(
            &model,
            "input_activation_sweep.json",
            &format!("expected_activation_{stem}.json"),
        );
        assert!(worst <= 5e-6, "{model}: worst sample error {worst:e}");
    }
}

/// Five-layer WaveNets with a different activation on each layer, GATED and
/// BLENDED: every one of the five is a primary activation and a gate activation in
/// each. The block path reaches a gate's activation through code of its own, so the
/// curve test above does not cover it.
#[test]
fn gated_and_blended_wavenets_match_namcore() {
    for name in ["activations_gated", "activations_blended"] {
        let model = format!("a2_{name}.nam");
        let layer = &load_json(&model)["config"]["layers"][0];
        for key in ["activation", "secondary_activation"] {
            let mut used: Vec<&str> = layer[key]
                .as_array()
                .expect("one activation per layer")
                .iter()
                .map(|a| a["type"].as_str().expect("dict form"))
                .collect();
            used.sort_unstable();
            let mut all: Vec<&str> = ACTIVATIONS.iter().map(|(n, _)| *n).collect();
            all.sort_unstable();
            assert_eq!(used, all, "{model}: {key}");
        }
        assert_both_paths(
            &model,
            &format!("input_a2_{name}.json"),
            &format!("expected_a2_{name}.json"),
        );
    }
}

/// `post_stack_head.nam` with Hardswish as the head's activation in place of ReLU.
#[test]
fn post_stack_head_with_hardswish_matches_namcore() {
    let model = "post_stack_head_hardswish.nam";
    assert_eq!(
        load_json(model)["config"]["head"]["activation"],
        "Hardswish"
    );
    assert_both_paths(
        model,
        "input_post_stack_head.json",
        "expected_post_stack_head_hardswish.json",
    );
}

/// NAM Core has two more activations: LeakyHardtanh, which it also reads spelled
/// `LeakyHardTanh`, and PReLU. Neither is implemented, and a file naming one is
/// refused by name. LeakyHardtanh in particular must not load as Hardtanh.
#[test]
fn leaky_hardtanh_and_prelu_are_still_refused() {
    for (name, spec) in [
        (
            "LeakyHardtanh",
            serde_json::json!({
                "type": "LeakyHardtanh", "min_val": -1.0, "max_val": 1.0,
                "min_slope": 0.01, "max_slope": 0.01
            }),
        ),
        ("LeakyHardtanh", serde_json::json!("LeakyHardtanh")),
        (
            "LeakyHardTanh",
            serde_json::json!({"type": "LeakyHardTanh"}),
        ),
        (
            "PReLU",
            serde_json::json!({"type": "PReLU", "negative_slopes": [0.04]}),
        ),
        ("PReLU", serde_json::json!("PReLU")),
    ] {
        let mut file = load_json("activation_hardtanh.nam");
        file["config"]["layers"][0]["activation"] = spec.clone();
        let nam = NamModel::from_json_str(&file.to_string()).expect("parses");
        match Model::from_nam(&nam) {
            Err(Error::UnsupportedActivation(refused)) => assert_eq!(refused, name, "{spec}"),
            other => panic!(
                "{spec}: expected UnsupportedActivation, got {:?}",
                other.err()
            ),
        }
    }
}
