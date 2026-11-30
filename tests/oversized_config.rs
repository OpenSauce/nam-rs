//! A crafted `.nam` must come back from the loader as an `Err`. It must never panic,
//! abort the process on a failed allocation, or keep the loader busy without end.
//!
//! The sizes these tests plant are ones the weight count does not depend on, so the
//! weight-count check alone lets them through: a dilation, the kernel of a head
//! convolution that has no weights, an LSTM's layer count. Each used to reach an
//! allocation or a loop unchecked (issue #72).
//!
//! Every case here returns before anything large is allocated. That is the point:
//! on the unfixed code several of them kill the whole test process.

// The planted sizes do not fit a 32-bit `usize`; there the parser refuses them first.
#![cfg(target_pointer_width = "64")]

use std::path::Path;

use nam_rs::{Error, Lstm, Model, NamModel, WaveNet};
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {name}: {e}"))
}

fn parse(file: &Value) -> NamModel {
    NamModel::from_json_str(&file.to_string()).expect("the crafted file still parses")
}

/// `reference_standard.nam` with its first dilation replaced, as in issue #72.
fn standard_with_first_dilation(dilation: u64) -> NamModel {
    let mut file = fixture("reference_standard.nam");
    file["config"]["layers"][0]["dilations"][0] = json!(dilation);
    parse(&file)
}

/// Every way of building a model from `model` must refuse it as too large.
fn assert_too_large(model: &NamModel, what: &str) {
    assert!(
        matches!(Model::from_nam(model), Err(Error::ConfigTooLarge)),
        "{what}: Model::from_nam"
    );
    assert!(
        matches!(
            Model::from_nam_without_prewarm(model),
            Err(Error::ConfigTooLarge)
        ),
        "{what}: Model::from_nam_without_prewarm"
    );
}

#[test]
fn a_dilation_that_overflows_usize_is_too_large_not_a_panic() {
    // Was: panic "conv history overflows usize". `2^63` overflows the history
    // length itself, `2^62` the buffer that holds it.
    for shift in [63, 62] {
        let model = standard_with_first_dilation(1 << shift);
        assert_too_large(&model, &format!("dilation 2^{shift}"));
        assert!(
            matches!(WaveNet::new(&model), Err(Error::ConfigTooLarge)),
            "dilation 2^{shift}: WaveNet::new"
        );
    }
}

#[test]
fn a_dilation_that_would_allocate_terabytes_is_too_large_not_an_abort() {
    // Was: "memory allocation of 281474976710656 bytes failed" and SIGABRT. Nothing
    // overflows here, so only a ceiling catches it.
    let model = standard_with_first_dilation(1 << 40);
    assert_too_large(&model, "dilation 2^40");
    assert!(matches!(WaveNet::new(&model), Err(Error::ConfigTooLarge)));
}

#[test]
fn an_oversized_dilation_in_a_nested_condition_dsp_is_too_large() {
    for shift in [63, 62, 40] {
        let mut file = fixture("condition_dsp_mono.nam");
        file["config"]["condition_dsp"]["config"]["layers"][0]["dilations"][0] =
            json!(1_u64 << shift);
        assert_too_large(&parse(&file), &format!("nested dilation 2^{shift}"));
    }
}

#[test]
fn an_oversized_dilation_in_a_container_submodel_is_too_large() {
    for shift in [63, 62, 40] {
        // Submodel 1 is a WaveNet; submodel 0, an LSTM, is built before it.
        let mut file = fixture("slimmable_container.nam");
        file["config"]["submodels"][1]["model"]["config"]["layers"][0]["dilations"][0] =
            json!(1_u64 << shift);
        assert_too_large(&parse(&file), &format!("submodel dilation 2^{shift}"));
    }
}

/// A one-layer, one-channel WaveNet (7 weights) with a post-stack head on top.
fn tiny_with_post_stack_head(head: Value, weights: usize) -> NamModel {
    parse(&json!({
        "version": "0.6.0",
        "architecture": "WaveNet",
        "config": {
            "layers": [{
                "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
                "kernel_size": 1, "dilations": [1], "activation": "ReLU",
                "gated": false, "head_bias": false
            }],
            "head": head,
            "head_scale": 1.0
        },
        "weights": vec![0.0; weights]
    }))
}

#[test]
fn an_oversized_kernel_on_a_weightless_head_conv_is_too_large() {
    // A post-stack head with zero hidden channels: its first conv is `1 -> 0`, which
    // has no weights whatever its kernel size, but still keeps `kernel - 1` samples of
    // input history. Was: "memory allocation of 8796093022200 bytes failed", SIGABRT.
    for shift in [63, 40] {
        let head = json!({
            "channels": 0, "out_channels": 1,
            "kernel_sizes": [1_u64 << shift, 1], "activation": "ReLU"
        });
        // 7 for the array, 1 bias for the head's last conv, 1 head_scale.
        let model = tiny_with_post_stack_head(head, 9);
        assert_too_large(&model, &format!("head kernel 2^{shift}"));
    }
}

#[test]
fn a_zero_kernel_on_a_head_conv_is_an_error_not_a_panic() {
    // Was: `kernel - 1` underflowing in the conv constructor.
    let head = json!({
        "channels": 1, "out_channels": 1, "kernel_sizes": [0], "activation": "ReLU"
    });
    let model = tiny_with_post_stack_head(head, 9);
    assert!(matches!(
        Model::from_nam(&model),
        Err(Error::UnsupportedFeature(_))
    ));
}

fn lstm(hidden_size: u64, num_layers: u64, weights: usize) -> NamModel {
    parse(&json!({
        "version": "0.5.4",
        "architecture": "LSTM",
        "config": { "input_size": 1, "hidden_size": hidden_size, "num_layers": num_layers },
        "weights": vec![0.5; weights]
    }))
}

#[test]
fn an_lstm_with_weightless_layers_is_an_error_not_an_abort() {
    // With `hidden_size` 0 a layer has no weights, so the weight count says nothing
    // about `num_layers`, which then sized an allocation. Was: a loop over every
    // claimed layer, then "memory allocation of 68719476736 bytes failed", SIGABRT.
    for num_layers in [1, 1 << 28, 1 << 40, u64::MAX] {
        let model = lstm(0, num_layers, 1);
        assert!(
            matches!(Lstm::new(&model), Err(Error::UnsupportedFeature(_))),
            "num_layers {num_layers}: Lstm::new"
        );
        assert!(
            matches!(Model::from_nam(&model), Err(Error::UnsupportedFeature(_))),
            "num_layers {num_layers}: Model::from_nam"
        );
    }
}

#[test]
fn an_lstm_layer_count_the_weights_cannot_back_is_an_error_not_a_hang() {
    // Was: the weight count walked the layers one at a time, so a huge `num_layers`
    // kept the loader busy for as long as that took (2^62 layers: for ever).
    assert!(matches!(
        Model::from_nam(&lstm(1, 1 << 40, 16)),
        Err(Error::WeightCountMismatch { .. })
    ));
    for num_layers in [1 << 62, u64::MAX] {
        assert!(
            matches!(
                Model::from_nam(&lstm(1, num_layers, 16)),
                Err(Error::ConfigTooLarge)
            ),
            "num_layers {num_layers}"
        );
    }
}

#[test]
fn no_committed_fixture_is_too_large() {
    // The ceilings must sit far above every real model. `wavenet_a2_feature_test.nam`
    // is the one fixture that does not load at all (see `tests/parser.rs`); it must
    // keep failing for its own reason, not this one.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut seen = 0;
    for entry in std::fs::read_dir(dir).expect("read tests/fixtures") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("nam") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        let built = Model::from_nam(&parse(&fixture(&name)));
        if name == "wavenet_a2_feature_test.nam" {
            assert!(
                !matches!(built, Err(Error::ConfigTooLarge)),
                "{name}: rejected as too large"
            );
        } else {
            assert!(built.is_ok(), "{name}: {:?}", built.err());
        }
        seen += 1;
    }
    assert!(seen >= 20, "only {seen} fixtures found");
}
