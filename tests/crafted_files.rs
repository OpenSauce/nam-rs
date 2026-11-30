//! Crafted `.nam` files that used to panic, abort the process on a failed allocation,
//! or stall the loader. Each now has to come back from the loader as an `Err`.
//!
//! What they share is a number the weight count does not pin down, so that a file can
//! carry exactly the weights its config asks for and still be nonsense: a dilation;
//! the kernel of a convolution that has no channels, and so no weights; an LSTM's
//! layer count; an `input_size` or `condition_size` that is not what the model feeds
//! that array. (Issue #72, and the review of its fix.)
//!
//! These are the cases found so far, each pinned. They are not a proof that there are
//! no others.
//!
//! Every case here returns before anything large is allocated. That is the point:
//! on the unfixed code several of them kill the whole test process.

// The planted sizes do not fit a 32-bit `usize`; there the parser refuses them first.
#![cfg(target_pointer_width = "64")]

use std::path::Path;

use nam_rs::{Error, Linear, Lstm, Model, NamModel, WaveNet};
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

/// `conv_head.nam`, whose one array has a 4-tap head, with `head_dilation` set on it.
fn conv_head_with_head_dilation(head_dilation: Value) -> Value {
    let mut file = fixture("conv_head.nam");
    file["config"]["layers"][0]["head"]["head_dilation"] = head_dilation;
    file
}

#[test]
fn an_oversized_head_dilation_is_too_large() {
    // `head_dilation` spaces out the taps of an array's head as `dilations` does a
    // layer's, and the weight count pins it down no better. The same three sizes:
    // two that overflow, one that would only allocate terabytes.
    for shift in [63, 62, 40] {
        let model = parse(&conv_head_with_head_dilation(json!(1_u64 << shift)));
        assert_too_large(&model, &format!("head_dilation 2^{shift}"));
        assert!(
            matches!(WaveNet::new(&model), Err(Error::ConfigTooLarge)),
            "head_dilation 2^{shift}: WaveNet::new"
        );
    }
}

#[test]
fn a_head_dilation_that_is_not_a_positive_integer_does_not_parse() {
    // NAM Core checks none of this. It runs a 0, with every tap of the head on the
    // current sample, and it reads outside its buffer on a negative one. Here the
    // parser refuses both, as it refuses a 0 in `dilations`.
    for bad in [json!(0), json!(-1), json!(2.5), json!(null), json!("3")] {
        let file = conv_head_with_head_dilation(bad.clone());
        assert!(
            matches!(
                NamModel::from_json_str(&file.to_string()),
                Err(Error::Json(_))
            ),
            "head_dilation {bad}"
        );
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

/// Every way of building a model from `model` must refuse it as malformed.
fn assert_unsupported(model: &NamModel, what: &str) {
    for (how, built) in [
        ("Model::from_nam", Model::from_nam(model).err()),
        (
            "Model::from_nam_without_prewarm",
            Model::from_nam_without_prewarm(model).err(),
        ),
    ] {
        assert!(
            matches!(built, Some(Error::UnsupportedFeature(_))),
            "{what}: {how} gave {built:?}"
        );
    }
}

/// `file` with as many weights as the loader says its config needs, nested models
/// included, so a file is refused (or not) for its shape and never for a miscount.
fn with_the_weights_it_asks_for(mut file: Value) -> NamModel {
    fn fill(file: &mut Value) {
        if let Some(nested) = file["config"].get_mut("condition_dsp") {
            fill(nested);
        }
        if let Some(submodels) = file["config"]
            .get_mut("submodels")
            .and_then(Value::as_array_mut)
        {
            submodels.iter_mut().for_each(|s| fill(&mut s["model"]));
        }
        if let Err(Error::WeightCountMismatch { expected, .. }) =
            Model::from_nam_without_prewarm(&parse(file))
        {
            file["weights"] = json!(vec![0.1; expected]);
        }
    }
    fill(&mut file);
    parse(&file)
}

/// One layer-array in the original (A1) form: two layers of kernel 3.
fn array(input_size: u64, condition_size: u64, channels: u64, head_size: u64) -> Value {
    json!({
        "input_size": input_size, "condition_size": condition_size,
        "channels": channels, "head_size": head_size,
        "kernel_size": 3, "dilations": [1, 2], "activation": "Tanh",
        "gated": false, "head_bias": false
    })
}

fn wavenet(layers: Vec<Value>) -> Value {
    json!({
        "version": "0.5.4",
        "architecture": "WaveNet",
        "config": { "layers": layers, "head": null, "head_scale": 0.5 },
        "weights": []
    })
}

#[test]
fn layer_arrays_that_do_not_fit_together_are_an_error_not_a_panic() {
    // The weight count takes each array's `input_size` and `condition_size` at its
    // word, so a file can carry exactly the weights its config asks for and still
    // describe arrays that cannot be wired up: an array reads the channels of the one
    // before it (the first reads the mono input), and with no `condition_dsp` the
    // conditioning is the mono input too. NAM Core checks none of this either and
    // hands the mismatched matrices to Eigen.
    //
    // Was, variously: a failed `debug_assert`, "range end index 3 out of range for
    // slice of length 2", or (in release) a model that loads and reads the wrong rows.
    let two = |input_size: u64, condition_size: u64| {
        wavenet(vec![
            array(1, 1, 2, 2),
            array(input_size, condition_size, 2, 1),
        ])
    };
    let nested_in = |nested: Value| {
        let mut outer = wavenet(vec![array(1, 1, 1, 1)]);
        outer["config"]["condition_dsp"] = nested;
        outer
    };
    let cases = [
        (
            "condition_size 2, mono conditioning",
            wavenet(vec![array(1, 2, 1, 1)]),
        ),
        ("condition_size 0", wavenet(vec![array(1, 0, 1, 1)])),
        ("first array input_size 3", wavenet(vec![array(3, 1, 1, 1)])),
        ("first array input_size 0", wavenet(vec![array(0, 1, 1, 1)])),
        ("channels 2 then input_size 5", two(5, 1)),
        ("channels 2 then input_size 1", two(1, 1)),
        ("channels 2 then input_size 0", two(0, 1)),
        ("second array condition_size 3", two(2, 3)),
        (
            "nested condition_dsp, input_size 3",
            nested_in(wavenet(vec![array(3, 1, 1, 1)])),
        ),
        (
            "nested condition_dsp, condition_size 2",
            nested_in(wavenet(vec![array(1, 2, 1, 1)])),
        ),
    ];
    for (what, file) in cases {
        let model = with_the_weights_it_asks_for(file);
        assert_unsupported(&model, what);
    }

    // The control: the same two arrays, wired up correctly, load and run.
    let model = with_the_weights_it_asks_for(two(2, 1));
    let mut built = Model::from_nam(&model).expect("arrays that fit together load");
    let mut buf = [0.25_f32; 300];
    built.process_buffer(&mut buf);
    assert!(buf.iter().all(|y| y.is_finite()));
}

#[test]
fn a_head_conv_with_no_channels_is_an_error_whatever_its_kernel() {
    // A post-stack head with zero hidden channels: its first conv is `1 -> 0` and its
    // second `0 -> 1`. Neither has weights whatever its kernel size, so the weight
    // count leaves both kernels free. The first still keeps `kernel - 1` samples of
    // input history; the second still walks its taps for every sample.
    // Was: "memory allocation of 8796093022200 bytes failed", SIGABRT.
    for kernel in [3, 1 << 17, 1 << 40, 1_u64 << 63] {
        for kernel_sizes in [json!([kernel, 1]), json!([1, kernel])] {
            let head = json!({
                "channels": 0, "out_channels": 1,
                "kernel_sizes": kernel_sizes, "activation": "ReLU"
            });
            // 7 for the array, 1 bias for the head's last conv, 1 head_scale.
            let model = tiny_with_post_stack_head(head, 9);
            assert_unsupported(&model, &format!("head kernels {kernel_sizes}"));
        }
    }

    // A one-conv head has no hidden channels to speak of, so the unused field can
    // say anything.
    let head = json!({
        "channels": 0, "out_channels": 1, "kernel_sizes": [3], "activation": "ReLU"
    });
    // 7 for the array, 3 + 1 for the conv, 1 head_scale.
    let model = tiny_with_post_stack_head(head, 12);
    assert!(Model::from_nam(&model).is_ok());
}

/// A one-layer WaveNet whose `head1x1` is active with no output channels, which
/// leaves the array's head rechannel, `0 -> head_size`, without weights. So the
/// weight count is 7 whatever the head's size and kernel: rechannel 1, conv 1 + 1,
/// mixin 1, layer 1x1 1 + 1, head_scale 1.
fn tiny_with_empty_head1x1(head_size: u64, head_kernel: u64) -> Value {
    json!({
        "version": "0.7.0",
        "architecture": "WaveNet",
        "config": {
            "layers": [{
                "input_size": 1, "condition_size": 1, "channels": 1,
                "kernel_size": 1, "dilations": [1], "activation": "ReLU",
                "head1x1": {"active": true, "out_channels": 0},
                "head": {"out_channels": head_size, "kernel_size": head_kernel, "bias": false}
            }],
            "head": null,
            "head_scale": 1.0
        },
        "weights": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    })
}

#[test]
fn an_array_head_with_no_input_channels_is_an_error_not_a_stall() {
    // The head rechannel has no weights, so its kernel is free, and it keeps no
    // history either, so only the receptive-field ceiling saw it. The file loaded,
    // and every sample of the prewarm then walked all the taps of a conv that reads
    // nothing: seconds in a debug build at 2^17, growing with the square.
    for kernel in [3, 1 << 15, 1 << 17, 1 << 20] {
        let model = parse(&tiny_with_empty_head1x1(1, kernel));
        assert_unsupported(&model, &format!("head kernel {kernel}"));
    }
}

#[test]
fn an_array_head_with_no_input_channels_cannot_free_its_width_either() {
    // The same weightless head rechannel leaves `head_size` free as well. A nested
    // `condition_dsp` may have any number of output channels, so this reached the
    // per-channel scratch buffers unchecked.
    // Was: "memory allocation of 4398046511104 bytes failed", SIGABRT.
    // The nested model was built, and the process killed, before the outer model's
    // weights were looked at, so the outer file needs none.
    let mut outer = wavenet(vec![array(1, 1 << 40, 1, 1)]);
    outer["config"]["condition_dsp"] = tiny_with_empty_head1x1(1 << 40, 1);
    assert_unsupported(&parse(&outer), "nested head_size 2^40");
}

#[test]
fn a_film_on_a_head1x1_that_is_not_there_is_an_error_not_a_panic() {
    // `head1x1_post_film` conditions the output of the head 1x1. With that 1x1
    // inactive, the weight count sized the FiLM from `head1x1.out_channels` and the
    // layer sized it from `channels`. Where the two differed, the conv constructor
    // panicked: "grouped conv weight count". NAM Core refuses the pairing outright,
    // whatever the widths ("Do not use post-head 1x1 FiLM if there is no head 1x1").
    let file = |head1x1: Value| {
        json!({
            "version": "0.7.0",
            "architecture": "WaveNet",
            "config": {
                "layers": [{
                    "input_size": 1, "condition_size": 1, "channels": 2,
                    "kernel_size": 2, "dilations": [1], "activation": "Tanh",
                    "head": {"out_channels": 1, "kernel_size": 1, "bias": false},
                    "head1x1": head1x1,
                    "head1x1_post_film": {"active": true, "shift": true, "groups": 1}
                }],
                "head": null,
                "head_scale": 1.0
            },
            "weights": []
        })
    };
    for head1x1 in [
        json!({"active": false, "out_channels": 1}), // the panic: 1 != channels
        json!({"active": false, "out_channels": 2}),
        json!({"active": false}),
    ] {
        let model = with_the_weights_it_asks_for(file(head1x1.clone()));
        assert_unsupported(&model, &format!("head1x1 {head1x1}"));
    }

    // With the 1x1 there, the FiLM has something to condition.
    let model = with_the_weights_it_asks_for(file(json!({"active": true, "out_channels": 1})));
    let mut built = Model::from_nam(&model).expect("a FiLM on an active head1x1 loads");
    let mut buf = [0.25_f32; 64];
    built.process_buffer(&mut buf);
    assert!(buf.iter().all(|y| y.is_finite()));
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

// ---- Linear ----
//
// A Linear's one size is `receptive_field`, the length of its response, and the
// history it allocates is that long. Every tap is a weight in the file, so the weight
// count does pin it down, provided the count is checked before anything is allocated.

fn linear_file(config: Value, weights: usize) -> Value {
    json!({
        "version": "0.5.4",
        "architecture": "Linear",
        "sample_rate": 48000,
        "config": config,
        "weights": vec![0.5; weights]
    })
}

fn linear(config: Value, weights: usize) -> NamModel {
    parse(&linear_file(config, weights))
}

/// Every way of building a Linear from `model` fails, with an error `expected` accepts.
fn assert_linear_refused(model: &NamModel, what: &str, expected: impl Fn(&Error) -> bool) {
    let raw = Linear::new(model).expect_err(what);
    assert!(expected(&raw), "{what}: Linear::new gave {raw:?}");
    let built = Model::from_nam(model).expect_err(what);
    assert!(expected(&built), "{what}: Model::from_nam gave {built:?}");
    let cold = Model::from_nam_without_prewarm(model).expect_err(what);
    assert!(
        expected(&cold),
        "{what}: Model::from_nam_without_prewarm gave {cold:?}"
    );
}

#[test]
fn a_linear_response_longer_than_its_weights_is_an_error_not_an_abort() {
    // NAM Core sizes its input buffer from `receptive_field` before it looks at the
    // weights: it allocates a buffer that long, or fails trying. Here the count is
    // compared first, so nothing is allocated for any of these. (Four weights are
    // too many for the first length and too few for the rest.)
    for receptive_field in [2, 5, 1 << 28, 1 << 40, 1 << 62, u64::MAX - 1] {
        for bias in [false, true] {
            let model = linear(
                json!({ "receptive_field": receptive_field, "bias": bias }),
                4,
            );
            assert_linear_refused(
                &model,
                &format!("receptive_field {receptive_field}, bias {bias}"),
                |e| {
                    matches!(e, Error::WeightCountMismatch { expected, found: 4 }
                        if *expected as u64 == receptive_field + u64::from(bias))
                },
            );
        }
    }
    // One more weight than `usize` can count: the bias on top of `usize::MAX` taps.
    let model = linear(json!({ "receptive_field": u64::MAX, "bias": true }), 4);
    assert_linear_refused(&model, "usize::MAX taps and a bias", |e| {
        matches!(e, Error::ConfigTooLarge)
    });
}

#[test]
fn a_linear_with_no_taps_is_an_error() {
    // NAM Core runs this one: its output is the bias, or silence. It is refused here
    // like the other zero widths, as a model that computes nothing.
    for (bias, weights) in [(false, 0), (true, 1), (false, 7)] {
        let model = linear(json!({ "receptive_field": 0, "bias": bias }), weights);
        assert_linear_refused(
            &model,
            &format!("bias {bias}"),
            |e| matches!(e, Error::UnsupportedFeature(why) if why.contains("receptive_field")),
        );
    }
}

#[test]
fn a_linear_with_other_channel_counts_is_an_error_that_names_them() {
    // NAM Core runs the first three shapes (and refuses the rest). Each file carries
    // the weights NAM Core's layout asks for at two taps, so it is the shape that is
    // refused here and not the weight count.
    for (in_channels, out_channels, weights) in [
        (2, 2, 2),
        (1, 2, 4),
        (2, 1, 4),
        (2, 3, 6),
        (0, 0, 2),
        (1, 0, 2),
    ] {
        let model = linear(
            json!({
                "receptive_field": 2, "bias": false,
                "in_channels": in_channels, "out_channels": out_channels
            }),
            weights,
        );
        let shape = format!("{in_channels} input and {out_channels} output");
        assert_linear_refused(
            &model,
            &shape,
            |e| matches!(e, Error::UnsupportedFeature(why) if why.contains(&shape)),
        );
    }

    // Left out of the file, both counts are 1, as in NAM Core.
    let mono = linear(json!({ "receptive_field": 2, "bias": false }), 2);
    loads_and_runs(&mono, "a Linear with no channel counts");
}

#[test]
fn a_crafted_linear_is_refused_wherever_it_is_nested() {
    let too_long = linear_file(json!({ "receptive_field": 1u64 << 40, "bias": false }), 4);

    let mut outer = fixture("condition_dsp_mono.nam");
    outer["config"]["condition_dsp"] = too_long.clone();
    assert!(
        matches!(
            Model::from_nam(&parse(&outer)),
            Err(Error::WeightCountMismatch { .. })
        ),
        "as a condition_dsp"
    );

    let mut container = fixture("slimmable_container.nam");
    container["config"]["submodels"][0]["model"] = too_long;
    assert!(
        matches!(
            Model::from_nam(&parse(&container)),
            Err(Error::WeightCountMismatch { .. })
        ),
        "as a container submodel"
    );
}

#[test]
fn a_linear_condition_dsp_counts_toward_the_wavenet_receptive_field_ceiling() {
    // On its own a Linear has no ceiling: it cannot be longer than the weights the
    // file carries. Nested, its taps are part of the receptive field of the WaveNet
    // around it, which is held to 2^20 samples for the whole chain.
    let taps = 1usize << 20;
    let long = linear_file(json!({ "receptive_field": taps, "bias": false }), taps);
    let alone = Model::from_nam(&parse(&long)).expect("a 2^20-tap Linear loads");
    assert_eq!(alone.receptive_field(), taps);

    let mut outer = fixture("condition_dsp_mono.nam");
    outer["config"]["condition_dsp"] = long;
    assert_too_large(&parse(&outer), "a WaveNet over a 2^20-tap Linear");
}

// ---- Shapes NAM Core refuses outright ----
//
// These did not panic here, but NAM Core will not build them, so there is no
// reference output for whatever this crate would compute from them.

/// A one-array A2 WaveNet, two channels wide, with `extra` keys added to the array.
fn a2_wavenet(extra: Value) -> Value {
    let mut layer = json!({
        "input_size": 1, "condition_size": 1, "channels": 2,
        "kernel_size": 2, "dilations": [1], "activation": "Tanh",
        "head": {"out_channels": 1, "kernel_size": 1, "bias": false}
    });
    for (key, value) in extra.as_object().expect("extra keys") {
        layer[key.as_str()] = value.clone();
    }
    json!({
        "version": "0.7.0",
        "architecture": "WaveNet",
        "config": { "layers": [layer], "head": null, "head_scale": 1.0 },
        "weights": []
    })
}

fn loads_and_runs(model: &NamModel, what: &str) {
    let mut built = Model::from_nam(model).unwrap_or_else(|e| panic!("{what}: {e:?}"));
    let mut buf = [0.25_f32; 64];
    built.process_buffer(&mut buf);
    assert!(buf.iter().all(|y| y.is_finite()), "{what}");
}

#[test]
fn a_layer_without_its_1x1_needs_a_bottleneck_as_wide_as_its_channels() {
    // With `layer1x1` inactive the bottleneck's output is the residual as it stands,
    // so it has to be `channels` wide. NAM Core: "When layer1x1.active is false,
    // bottleneck must equal channels".
    for bottleneck in [1, 3] {
        let model = with_the_weights_it_asks_for(a2_wavenet(json!({
            "bottleneck": bottleneck, "layer1x1": {"active": false, "groups": 1}
        })));
        assert_unsupported(
            &model,
            &format!("inactive layer1x1, bottleneck {bottleneck}"),
        );
    }

    let model = with_the_weights_it_asks_for(a2_wavenet(json!({
        "bottleneck": 2, "layer1x1": {"active": false, "groups": 1}
    })));
    loads_and_runs(&model, "inactive layer1x1, bottleneck == channels");
    let model = with_the_weights_it_asks_for(a2_wavenet(json!({
        "bottleneck": 1, "layer1x1": {"active": true, "groups": 1}
    })));
    loads_and_runs(&model, "active layer1x1, bottleneck < channels");
}

#[test]
fn a_film_on_a_layer1x1_that_is_not_there_is_an_error() {
    // NAM Core: "layer1x1_post_film cannot be active when layer1x1 is not active".
    let film = json!({"active": true, "shift": true, "groups": 1});
    let model = with_the_weights_it_asks_for(a2_wavenet(json!({
        "layer1x1": {"active": false, "groups": 1}, "layer1x1_post_film": film
    })));
    assert_unsupported(&model, "layer1x1_post_film on an inactive layer1x1");

    let model = with_the_weights_it_asks_for(a2_wavenet(json!({
        "layer1x1": {"active": true, "groups": 1}, "layer1x1_post_film": film
    })));
    loads_and_runs(&model, "layer1x1_post_film on an active layer1x1");
}

#[test]
fn an_array_must_be_as_wide_as_the_head_output_before_it() {
    // NAM Core: "channels of layer 1 doesn't match head_size of preceding layer".
    // The second array here takes the first one's two-wide head output into a
    // two-wide bottleneck, so the head sums line up and this crate ran it; NAM Core
    // compares against `channels` (4) and refuses.
    let second = |channels: u64, bottleneck: u64| {
        json!({
            "input_size": 2, "condition_size": 1, "channels": channels,
            "bottleneck": bottleneck, "layer1x1": {"active": true, "groups": 1},
            "kernel_size": 2, "dilations": [1], "activation": "Tanh",
            "head": {"out_channels": 1, "kernel_size": 1, "bias": false}
        })
    };
    let first = json!({
        "input_size": 1, "condition_size": 1, "channels": 2,
        "kernel_size": 2, "dilations": [1], "activation": "Tanh",
        "head": {"out_channels": 2, "kernel_size": 1, "bias": false}
    });
    let file = |second: Value| {
        json!({
            "version": "0.7.0",
            "architecture": "WaveNet",
            "config": { "layers": [first.clone(), second], "head": null, "head_scale": 1.0 },
            "weights": []
        })
    };
    let model = with_the_weights_it_asks_for(file(second(4, 2)));
    assert_unsupported(&model, "channels 4 after a head_size of 2");

    let model = with_the_weights_it_asks_for(file(second(2, 2)));
    loads_and_runs(&model, "channels 2 after a head_size of 2");
}

/// `slimmable_container.nam` (max_values 0.33, 0.66, 1.0) with other thresholds.
fn container_with_max_values(max_values: [f64; 3]) -> NamModel {
    let mut file = fixture("slimmable_container.nam");
    for (i, v) in max_values.into_iter().enumerate() {
        file["config"]["submodels"][i]["max_value"] = json!(v);
    }
    parse(&file)
}

#[test]
fn container_thresholds_must_ascend_and_reach_one() {
    // NAM Core: "submodels must be sorted by ascending max_value" (strictly), and
    // "last submodel max_value must be >= 1.0". Out of order, a submodel cannot be
    // reached by the width dial at all.
    for (max_values, what) in [
        ([0.66, 0.33, 1.0], "out of order"),
        ([0.33, 0.33, 1.0], "a repeated threshold"),
        ([0.33, 1.0, 0.66], "the last one below its neighbour"),
        ([0.33, 0.66, 0.99], "the last one below 1.0"),
    ] {
        assert_unsupported(&container_with_max_values(max_values), what);
    }
    for max_values in [[0.33, 0.66, 1.0], [0.1, 0.2, 5.0]] {
        Model::from_nam(&container_with_max_values(max_values))
            .unwrap_or_else(|e| panic!("{max_values:?}: {e:?}"));
    }
}

// --- Sample rates of nested models ---
//
// NAM Core v0.6.0 holds a nested model to the sample rate of the model around it,
// by one rule for a container's submodel and a stricter one for a WaveNet's
// `condition_dsp`. The verdicts in the tables below are NAM Core's own, not a
// reading of its source: `nam_core_gives_the_same_verdict_on_every_nested_sample_rate`
// loads each file with the oracle.

/// In the tables, a model whose file has no `sample_rate` key.
const NONE: &str = "none";

/// Make `model`, a file or a model nested in one, state `rate`: a number as the
/// JSON would hold it, or [`NONE`] for no `sample_rate` key at all.
fn set_rate(model: &mut Value, rate: &str) {
    if rate == NONE {
        model.as_object_mut().unwrap().remove("sample_rate");
    } else {
        model["sample_rate"] = serde_json::from_str(rate).expect("a rate is a JSON number");
    }
}

/// (the container's rate, one submodel's, whether NAM Core loads the file).
///
/// NAM Core: "submodel sample rate mismatch". A rate that a file does not state is
/// unknown and matches anything, on either side. So does a `-1`, which is what NAM
/// Core holds for unknown.
const CONTAINER_RATES: &[(&str, &str, bool)] = &[
    ("48000", "48000", true),
    ("48000", "44100", false),
    ("48000", NONE, true),
    (NONE, "44100", true),
    (NONE, NONE, true),
    ("-1", "44100", true),
    ("48000", "-1", true),
];

/// `slimmable_container.nam`, whose submodels all state 48 kHz, with other rates on
/// the container and on its WaveNet submodel.
fn container_at(container: &str, submodel: &str) -> Value {
    let mut file = fixture("slimmable_container.nam");
    set_rate(&mut file, container);
    set_rate(&mut file["config"]["submodels"][1]["model"], submodel);
    file
}

#[test]
fn container_submodels_must_share_the_container_sample_rate() {
    for &(container, submodel, loads) in CONTAINER_RATES {
        let what = format!("container {container}, submodel {submodel}");
        let model = parse(&container_at(container, submodel));
        if loads {
            Model::from_nam(&model).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        } else {
            assert_unsupported(&model, &what);
        }
    }
}

/// The fixtures with a `condition_dsp` that load: one for each architecture it can
/// be, and one whose `condition_dsp` has several output channels. Each states
/// 48 kHz twice.
const CONDITION_DSP_FIXTURES: &[&str] = &[
    "condition_dsp_linear.nam",
    "condition_dsp_lstm.nam",
    "condition_dsp_mono.nam",
    "wavenet_condition_dsp.nam",
];

/// (the WaveNet's rate, its `condition_dsp`'s, whether NAM Core loads the file).
///
/// NAM Core: "Condition DSP expected sample rate (..) doesn't match WaveNet expected
/// sample rate". Unlike a container's, this rule has no exception for a rate that a
/// file does not state: unknown matches only unknown, so the two models state the
/// same rate or neither states one.
const CONDITION_DSP_RATES: &[(&str, &str, bool)] = &[
    ("48000", "48000", true),
    ("44100", "44100", true),
    ("48000", "48000.0", true),
    (NONE, NONE, true),
    ("48000", "44100", false),
    ("44100", "48000", false),
    // Stated on one side only. The 48 kHz that `expected_sample_rate` assumes for a
    // file that states none would make the first two of these a match.
    ("48000", NONE, false),
    (NONE, "48000", false),
    (NONE, "44100", false),
    // `-1` is what NAM Core holds for unknown, so a file that states it has stated
    // nothing.
    ("-1", NONE, true),
    (NONE, "-1", true),
    ("-1", "48000", false),
];

/// The fixture `name` with other rates on the WaveNet and on its `condition_dsp`.
fn condition_dsp_at(name: &str, wavenet: &str, condition_dsp: &str) -> Value {
    let mut file = fixture(name);
    set_rate(&mut file, wavenet);
    set_rate(&mut file["config"]["condition_dsp"], condition_dsp);
    file
}

#[test]
fn a_condition_dsp_must_be_at_its_wavenets_sample_rate() {
    for name in CONDITION_DSP_FIXTURES {
        for &(wavenet, condition_dsp, loads) in CONDITION_DSP_RATES {
            let what = format!("{name}: WaveNet {wavenet}, condition_dsp {condition_dsp}");
            let model = parse(&condition_dsp_at(name, wavenet, condition_dsp));
            if loads {
                loads_and_runs(&model, &what);
                WaveNet::new(&model).unwrap_or_else(|e| panic!("{what}: WaveNet::new: {e:?}"));
            } else {
                assert_unsupported(&model, &what);
                assert!(
                    matches!(WaveNet::new(&model), Err(Error::UnsupportedFeature(_))),
                    "{what}: WaveNet::new"
                );
            }
        }
    }
}

#[test]
fn the_error_for_a_condition_dsp_at_another_sample_rate_names_both_rates() {
    // The two files of issue #88, and the same two with the rate left out of the
    // nested model.
    for name in ["condition_dsp_linear.nam", "wavenet_condition_dsp.nam"] {
        for (condition_dsp, in_words) in [("44100", "44100 Hz"), (NONE, "none stated")] {
            let model = parse(&condition_dsp_at(name, "48000", condition_dsp));
            let Err(Error::UnsupportedFeature(why)) = Model::from_nam(&model) else {
                panic!("{name}: a condition_dsp at {condition_dsp} under 48000 loaded");
            };
            assert!(
                why.contains("condition_dsp") && why.contains(in_words) && why.contains("48000 Hz"),
                "{name}, condition_dsp {condition_dsp}: {why}"
            );
        }
    }
}

/// (the outer WaveNet's rate, its `condition_dsp`'s, the rate of that WaveNet's own
/// `condition_dsp`, whether NAM Core loads the file).
///
/// Each `condition_dsp` is held to the WaveNet directly above it, so all three state
/// the same rate or none of them states one.
const TWO_DEEP_RATES: &[(&str, &str, &str, bool)] = &[
    ("48000", "48000", "48000", true),
    (NONE, NONE, NONE, true),
    ("48000", "48000", "44100", false),
    ("48000", "44100", "44100", false),
    ("48000", "44100", "48000", false),
    ("48000", "48000", NONE, false),
    ("48000", NONE, NONE, false),
    ("48000", NONE, "48000", false),
    (NONE, NONE, "48000", false),
    (NONE, "48000", "48000", false),
];

/// A `condition_dsp` two levels down. `condition_dsp_mono.nam` takes a one-channel
/// `condition_dsp` and is one channel wide itself, so the whole file can stand where
/// its own `condition_dsp` does.
fn two_deep_at(outer: &str, middle: &str, innermost: &str) -> Value {
    let mut file = fixture("condition_dsp_mono.nam");
    set_rate(&mut file, outer);
    file["config"]["condition_dsp"] = condition_dsp_at("condition_dsp_mono.nam", middle, innermost);
    file
}

#[test]
fn a_condition_dsp_two_levels_down_is_held_to_the_wavenet_above_it() {
    for &(outer, middle, innermost, loads) in TWO_DEEP_RATES {
        let what =
            format!("WaveNet {outer}, condition_dsp {middle}, its condition_dsp {innermost}");
        let model = parse(&two_deep_at(outer, middle, innermost));
        if loads {
            loads_and_runs(&model, &what);
        } else {
            assert_unsupported(&model, &what);
        }
    }
}

/// (the container's rate, its WaveNet submodel's, the rate of that WaveNet's
/// `condition_dsp`, whether NAM Core loads the file).
///
/// The `condition_dsp` is held to the submodel and never to the container, and the
/// two rules differ. A submodel that states no rate goes with a container at any
/// rate, but its `condition_dsp` must then state none either: the fourth row is
/// refused though no two rates in the file differ.
const SUBMODEL_RATES: &[(&str, &str, &str, bool)] = &[
    ("48000", "48000", "48000", true),
    ("48000", NONE, NONE, true),
    (NONE, "48000", "48000", true),
    ("48000", NONE, "48000", false),
    ("48000", "48000", NONE, false),
    ("48000", "48000", "44100", false),
    (NONE, "48000", "44100", false),
    (NONE, NONE, NONE, true),
    (NONE, NONE, "48000", false),
    // The submodel and its `condition_dsp` agree, and the container decides.
    ("48000", "44100", "44100", false),
    (NONE, "44100", "44100", true),
];

/// A container whose one submodel is `condition_dsp_mono.nam`.
fn submodel_at(container: &str, wavenet: &str, condition_dsp: &str) -> Value {
    let submodel = condition_dsp_at("condition_dsp_mono.nam", wavenet, condition_dsp);
    let mut file = json!({
        "version": "0.7.0",
        "architecture": "SlimmableContainer",
        "config": { "submodels": [{ "max_value": 1.0, "model": submodel }] },
        "weights": []
    });
    set_rate(&mut file, container);
    file
}

#[test]
fn a_submodels_condition_dsp_is_held_to_the_submodel_not_to_the_container() {
    for &(container, wavenet, condition_dsp, loads) in SUBMODEL_RATES {
        let what =
            format!("container {container}, submodel {wavenet}, its condition_dsp {condition_dsp}");
        let model = parse(&submodel_at(container, wavenet, condition_dsp));
        if loads {
            loads_and_runs(&model, &what);
        } else {
            assert_unsupported(&model, &what);
        }
    }
}

/// Why the NAM Core oracle refuses `file`, `Ok` when it loads it, or `None` when the
/// oracle is not built.
fn nam_core_verdict(label: &str, file: &Value) -> Option<Result<(), String>> {
    let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/build/oracle");
    if !oracle.exists() {
        return None;
    }
    // Tests run in parallel and share the directory, so the name is this caller's own.
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("nam_core_rate_{label}.nam"));
    std::fs::write(&path, file.to_string()).expect("write scratch file");
    let output = std::process::Command::new(&oracle)
        .arg("--prewarm-samples")
        .arg(&path)
        .output()
        .expect("run the oracle");
    Some(if output.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).into_owned())
    })
}

/// The tables above against the live NAM Core oracle, so they are its verdicts and
/// not a reading of its source. Every row goes through NAM Core, and when it refuses
/// one it has to be for the sample rate. Run it after moving the NAM Core submodule.
/// Skips when the oracle binary is not built, as in CI.
#[test]
fn nam_core_gives_the_same_verdict_on_every_nested_sample_rate() {
    let mut cases: Vec<(String, Value, bool)> = Vec::new();
    for &(container, submodel, loads) in CONTAINER_RATES {
        let what = format!("container {container}, submodel {submodel}");
        cases.push((what, container_at(container, submodel), loads));
    }
    for name in CONDITION_DSP_FIXTURES {
        for &(wavenet, condition_dsp, loads) in CONDITION_DSP_RATES {
            let what = format!("{name}: WaveNet {wavenet}, condition_dsp {condition_dsp}");
            cases.push((what, condition_dsp_at(name, wavenet, condition_dsp), loads));
        }
    }
    for &(outer, middle, innermost, loads) in TWO_DEEP_RATES {
        let what = format!("two deep: {outer}, {middle}, {innermost}");
        cases.push((what, two_deep_at(outer, middle, innermost), loads));
    }
    for &(container, wavenet, condition_dsp, loads) in SUBMODEL_RATES {
        let what = format!("in a container: {container}, {wavenet}, {condition_dsp}");
        cases.push((what, submodel_at(container, wavenet, condition_dsp), loads));
    }

    for (i, (what, file, expect_loads)) in cases.iter().enumerate() {
        let Some(verdict) = nam_core_verdict(&i.to_string(), file) else {
            eprintln!("skip: oracle binary not built");
            return;
        };
        match (&verdict, expect_loads) {
            (Ok(()), true) => {}
            (Err(why), false) => assert!(
                why.contains("sample rate"),
                "{what}: NAM Core refused the file for another reason: {why}"
            ),
            _ => panic!("NAM Core on {what}: expected loads = {expect_loads}, got {verdict:?}"),
        }
    }
    eprintln!("NAM Core agreed on {} sample rate verdicts", cases.len());
}

#[test]
fn every_committed_fixture_still_loads() {
    // The ceilings must sit far above every real model, and the wiring checks must
    // pass every shape NAM Core runs. `wavenet_a2_feature_test.nam` is the one fixture
    // that does not load at all (see `tests/parser.rs`); it must keep failing for its
    // own reason, mixed gating modes, and not for any of the checks tested here.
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
                matches!(&built, Err(Error::UnsupportedFeature(why)) if why.contains("gating")),
                "{name}: {:?}",
                built.err()
            );
        } else {
            assert!(built.is_ok(), "{name}: {:?}", built.err());
        }
        seen += 1;
    }
    assert!(seen >= 20, "only {seen} fixtures found");
}

// ---------------------------------------------------------------------------
// Sequential: NAM Core's load rules, and where this crate draws the line elsewhere.
// ---------------------------------------------------------------------------

/// A Sequential file around `models`, stating 48 kHz.
fn sequential(models: Vec<Value>) -> Value {
    json!({
        "version": "0.7.0",
        "architecture": "Sequential",
        "config": { "models": models },
        "weights": [],
        "sample_rate": 48000,
    })
}

/// `file` stating `rate`, or no rate at all for `Value::Null`.
fn at_rate(mut file: Value, rate: Value) -> Value {
    match rate {
        Value::Null => {
            file.as_object_mut().unwrap().remove("sample_rate");
        }
        rate => file["sample_rate"] = rate,
    }
    file
}

/// What this crate makes of a crafted Sequential file.
#[derive(Debug)]
enum Ours {
    Loads,
    /// The loader refuses it: not a `.nam` document this crate reads.
    Json,
    UnsupportedArchitecture,
    UnsupportedVersion(&'static str),
    /// `Model::from_nam` refuses it, with a message that contains this.
    UnsupportedFeature(&'static str),
    WeightCountMismatch {
        expected: usize,
        found: usize,
    },
    ConfigTooLarge,
}

/// One crafted file: whether NAM Core v0.6.0 loads it, and what this crate does.
struct LoadRule {
    label: &'static str,
    file: Value,
    nam_core_loads: bool,
    ours: Ours,
}

/// Every Sequential load rule, as a file that breaks it or sits just inside it.
///
/// `nam_core_loads` is NAM Core's own verdict, not a reading of `sequential.cpp`:
/// `nam_core_gives_these_verdicts_on_the_sequential_load_rules` puts each file
/// through the oracle. Where the two columns disagree the comment says why.
fn sequential_load_rules() -> Vec<LoadRule> {
    let wavenet = || fixture("reference.nam");
    let lstm = || fixture("reference_lstm.nam");
    let linear = || fixture("linear_short.nam");
    let linear_bias = || fixture("linear_short_bias.nam");
    let none = || Value::Null;
    let chain = || sequential(vec![wavenet(), linear()]);
    // A WaveNet with three output channels: NAM Core's `condition_dsp` example.
    let three_out = || fixture("wavenet_condition_dsp.nam")["config"]["condition_dsp"].clone();
    // A Linear with two input channels and the weights NAM Core wants for one.
    let two_in = || {
        let mut file = linear();
        file["config"]["in_channels"] = json!(2);
        let taps = file["weights"].as_array().unwrap().clone();
        file["weights"] = [taps.clone(), taps].concat().into();
        file
    };
    let container = |last: Value| {
        let mut file = fixture("slimmable_container.nam");
        file["config"]["submodels"][2]["model"] = last;
        file
    };
    let conditioned_by = |condition_dsp: Value| {
        let mut file = fixture("condition_dsp_mono.nam");
        file["config"]["condition_dsp"] = condition_dsp;
        file
    };

    let mut rules = Vec::new();
    let mut rule = |label, file, nam_core_loads, ours| {
        rules.push(LoadRule {
            label,
            file,
            nam_core_loads,
            ours,
        })
    };

    // --- The layout -----------------------------------------------------------
    rule("a WaveNet then a Linear", chain(), true, Ours::Loads);
    rule("one child", sequential(vec![lstm()]), true, Ours::Loads);
    rule(
        "no children",
        sequential(vec![]),
        false,
        Ours::UnsupportedFeature("empty Sequential"),
    );
    let mut file = chain();
    file["config"].as_object_mut().unwrap().remove("models");
    rule("no models key", file, false, Ours::Json);
    let mut file = chain();
    file["config"]["models"] = json!({ "first": wavenet() });
    rule("models is an object", file, false, Ours::Json);
    rule(
        "a child that is a number",
        sequential(vec![wavenet(), json!(3)]),
        false,
        Ours::Json,
    );
    for (label, key) in [
        ("a child without a version", "version"),
        ("a child without an architecture", "architecture"),
        ("a child without a config", "config"),
        ("a child without weights", "weights"),
    ] {
        let mut child = linear();
        child.as_object_mut().unwrap().remove(key);
        rule(label, sequential(vec![wavenet(), child]), false, Ours::Json);
    }
    let mut file = chain();
    file["weights"] = json!([0.5]);
    rule(
        "weights at the top level",
        file,
        false,
        Ours::WeightCountMismatch {
            expected: 0,
            found: 1,
        },
    );
    // The older layout: bare child configs, the weights concatenated on top. NAM
    // Core stops at the weights; the parser here stops at the first bare child.
    let weights = [
        wavenet()["weights"].as_array().unwrap().clone(),
        linear()["weights"].as_array().unwrap().clone(),
    ]
    .concat();
    let mut file = sequential(vec![
        wavenet()["config"].clone(),
        linear()["config"].clone(),
    ]);
    rule(
        "the older layout, without its weights",
        file.clone(),
        false,
        Ours::Json,
    );
    file["weights"] = weights.into();
    rule("the older layout", file, false, Ours::Json);
    let mut file = chain();
    file["architecture"] = json!("sequential");
    rule(
        "the architecture in lower case",
        file,
        false,
        Ours::UnsupportedArchitecture,
    );

    // --- Sample rates: every stated one must be the same ----------------------
    rule(
        "rate: only the children state one",
        at_rate(chain(), none()),
        true,
        Ours::Loads,
    );
    rule(
        "rate: nobody states one",
        at_rate(
            sequential(vec![at_rate(wavenet(), none()), at_rate(lstm(), none())]),
            none(),
        ),
        true,
        Ours::Loads,
    );
    rule(
        "rate: one child states none",
        sequential(vec![at_rate(wavenet(), none()), linear()]),
        true,
        Ours::Loads,
    );
    rule(
        "rate: the wrapper differs from its children",
        at_rate(chain(), json!(44100)),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "rate: the children differ and the wrapper states none",
        at_rate(
            sequential(vec![wavenet(), at_rate(linear(), json!(44100))]),
            none(),
        ),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "rate: the second child differs from the wrapper",
        sequential(vec![wavenet(), at_rate(linear(), json!(44100))]),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "rate: the first child states none, the second differs from the wrapper",
        sequential(vec![
            at_rate(wavenet(), none()),
            at_rate(linear(), json!(44100)),
        ]),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "rate: only the second child states one",
        at_rate(
            sequential(vec![
                at_rate(wavenet(), none()),
                at_rate(lstm(), json!(44100)),
            ]),
            none(),
        ),
        true,
        Ours::Loads,
    );
    // NAM Core writes an unknown rate as -1, and reads one in a file the same way.
    rule(
        "rate: the wrapper says -1",
        at_rate(sequential(vec![at_rate(lstm(), json!(44100))]), json!(-1)),
        true,
        Ours::Loads,
    );
    rule(
        "rate: a child says -1",
        sequential(vec![at_rate(lstm(), json!(-1)), linear()]),
        true,
        Ours::Loads,
    );
    // A nested Sequential that states no rate presents its children's.
    let inner_at = |rate: Value| {
        at_rate(
            sequential(vec![at_rate(lstm(), none()), at_rate(lstm(), rate)]),
            none(),
        )
    };
    rule(
        "rate: a nested chain's children differ from the outer chain",
        sequential(vec![inner_at(json!(44100)), linear()]),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "rate: a nested chain's children agree with the outer chain",
        sequential(vec![inner_at(json!(48000)), linear()]),
        true,
        Ours::Loads,
    );
    rule(
        "rate: a nested chain states none anywhere",
        sequential(vec![inner_at(none()), linear()]),
        true,
        Ours::Loads,
    );
    rule(
        "rate: a submodel chain's children differ from the container",
        container(inner_at(json!(44100))),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "rate: a submodel chain's own rate differs from the container",
        container(at_rate(inner_at(none()), json!(44100))),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "rate: a submodel chain states none anywhere",
        container(inner_at(none())),
        true,
        Ours::Loads,
    );

    // --- Children are held to their own rules ---------------------------------
    let mut child = linear();
    child["version"] = json!("0.4.0");
    rule(
        "a child of an unsupported version",
        sequential(vec![wavenet(), child]),
        false,
        Ours::UnsupportedVersion("0.4.0"),
    );
    let mut child = linear();
    child["version"] = json!("0.7.3");
    rule(
        "a child of a later 0.7.x",
        sequential(vec![wavenet(), child]),
        true,
        Ours::Loads,
    );
    let mut child = linear();
    child["architecture"] = json!("Transformer");
    rule(
        "a child of an unknown architecture",
        sequential(vec![wavenet(), child]),
        false,
        Ours::Json,
    );
    let mut child = linear();
    child["weights"].as_array_mut().unwrap().pop();
    rule(
        "a child one weight short",
        sequential(vec![wavenet(), child]),
        false,
        Ours::WeightCountMismatch {
            expected: 61,
            found: 60,
        },
    );
    // Adjacent children must agree on the channel count. Here every model is mono,
    // so the child that is not is refused for that, with its own error.
    rule(
        "channels: three out into one in",
        sequential(vec![three_out(), linear()]),
        false,
        Ours::UnsupportedFeature("mono-output"),
    );
    rule(
        "channels: one out into two in",
        sequential(vec![wavenet(), two_in()]),
        false,
        Ours::UnsupportedFeature("2 input"),
    );

    // --- Nesting ----------------------------------------------------------------
    rule(
        "a chain in a chain",
        sequential(vec![chain(), lstm()]),
        true,
        Ours::Loads,
    );
    rule(
        "a container in a chain",
        sequential(vec![fixture("slimmable_container.nam"), linear()]),
        true,
        Ours::Loads,
    );
    rule(
        "a chain as a container's submodel",
        container(chain()),
        true,
        Ours::Loads,
    );

    // --- What NAM Core loads and this crate does not ----------------------------
    // Mono only: NAM Core's chain takes the first child's input channels and gives
    // the last child's output channels.
    rule(
        "channels: the last child has three outputs",
        sequential(vec![linear(), three_out()]),
        true,
        Ours::UnsupportedFeature("mono-output"),
    );
    rule(
        "channels: the first child has two inputs",
        sequential(vec![two_in(), linear()]),
        true,
        Ours::UnsupportedFeature("2 input"),
    );
    // A chain is not settled by the WaveNet it conditions, and NAM Core v0.6.0
    // crashes running one that has a WaveNet child, so there is nothing to match.
    rule(
        "a chain as a condition_dsp",
        conditioned_by(sequential(vec![lstm(), linear_bias()])),
        true,
        Ours::UnsupportedFeature("condition_dsp"),
    );
    // The rate check comes first and reads the rate the chain presents, so a chain
    // at the wrong rate is refused for that, as in NAM Core, and one that takes the
    // right rate from its children gets as far as being refused for what it is.
    rule(
        "a chain as a condition_dsp, its rate from its children",
        conditioned_by(at_rate(sequential(vec![lstm(), linear_bias()]), none())),
        true,
        Ours::UnsupportedFeature("a Sequential as a condition_dsp"),
    );
    rule(
        "a chain as a condition_dsp, its children at another rate",
        conditioned_by(at_rate(
            sequential(vec![
                at_rate(lstm(), json!(44100)),
                at_rate(lstm(), json!(44100)),
            ]),
            none(),
        )),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "a chain as a condition_dsp, no rate anywhere in it",
        conditioned_by(at_rate(
            sequential(vec![at_rate(lstm(), none()), at_rate(lstm(), none())]),
            none(),
        )),
        false,
        Ours::UnsupportedFeature("sample rate"),
    );
    rule(
        "a chain in a container as a condition_dsp",
        conditioned_by(container(sequential(vec![lstm(), linear_bias()]))),
        true,
        Ours::UnsupportedFeature("condition_dsp"),
    );
    // A Linear with no taps is refused wherever it is (see the Linear tests).
    let mut child = linear();
    child["config"]["receptive_field"] = json!(0);
    child["weights"] = json!([]);
    rule(
        "a child Linear with no taps",
        sequential(vec![wavenet(), child]),
        true,
        Ours::UnsupportedFeature("receptive_field"),
    );
    // The loader's ceilings: nesting deeper than the JSON parser goes, and a chain
    // that would take more than `2^20` samples of silence to settle.
    let mut deep = sequential(vec![linear()]);
    for _ in 0..60 {
        deep = sequential(vec![deep]);
    }
    rule("sixty chains deep", deep, true, Ours::Json);
    let slow = at_rate(lstm(), json!(768_000));
    rule(
        "three LSTMs that each prewarm for 384,000 samples",
        at_rate(sequential(vec![slow; 3]), json!(768_000)),
        true,
        Ours::ConfigTooLarge,
    );

    rules
}

#[test]
fn sequential_load_rules_hold() {
    for LoadRule {
        label, file, ours, ..
    } in sequential_load_rules()
    {
        let result = NamModel::from_json_str(&file.to_string()).and_then(|nam| {
            // Both constructors, and they have to agree.
            let cold = Model::from_nam_without_prewarm(&nam).map(drop);
            let built = Model::from_nam(&nam).map(drop);
            assert_eq!(built.is_ok(), cold.is_ok(), "{label}: {built:?} / {cold:?}");
            built
        });
        let as_expected = match (&ours, &result) {
            (Ours::Loads, Ok(())) => true,
            (Ours::Json, Err(Error::Json(_))) => true,
            (Ours::UnsupportedArchitecture, Err(Error::UnsupportedArchitecture(_))) => true,
            (Ours::UnsupportedVersion(want), Err(Error::UnsupportedVersion(found))) => {
                found == want
            }
            (Ours::UnsupportedFeature(want), Err(Error::UnsupportedFeature(why))) => {
                why.contains(want)
            }
            (
                Ours::WeightCountMismatch { expected, found },
                Err(Error::WeightCountMismatch {
                    expected: e,
                    found: f,
                }),
            ) => (expected, found) == (e, f),
            (Ours::ConfigTooLarge, Err(Error::ConfigTooLarge)) => true,
            _ => false,
        };
        assert!(as_expected, "{label}: expected {ours:?}, got {result:?}");
    }
}

/// The `nam_core_loads` column of `sequential_load_rules` against the live NAM Core
/// oracle. Run it after moving the NAM Core submodule: a rule that has changed
/// fails here. Skips when the oracle binary is not built, as in CI.
#[test]
fn nam_core_gives_these_verdicts_on_the_sequential_load_rules() {
    let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/build/oracle");
    if !oracle.exists() {
        eprintln!("skip: oracle binary not built");
        return;
    }
    let scratch = std::env::temp_dir().join(format!(
        "nam_rs_sequential_load_rules_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&scratch).unwrap();
    let mut checked = 0;
    for (i, rule) in sequential_load_rules().into_iter().enumerate() {
        let path = scratch.join(format!("rule_{i}.nam"));
        std::fs::write(&path, rule.file.to_string()).unwrap();
        let output = std::process::Command::new(&oracle)
            .arg("--prewarm-samples")
            .arg(&path)
            .output()
            .expect("run the oracle");
        assert_eq!(
            output.status.success(),
            rule.nam_core_loads,
            "NAM Core on {:?}: {}",
            rule.label,
            String::from_utf8_lossy(&output.stderr)
        );
        checked += 1;
    }
    std::fs::remove_dir_all(&scratch).ok();
    eprintln!("NAM Core agreed on {checked} Sequential load verdicts");
}

#[test]
fn a_sequential_shares_one_history_budget_between_its_children() {
    // As a container does between its submodels: each child fits the budget on its
    // own, and the chain of them does not. Refused before any child is built.
    let child = |dilation: u64| {
        let mut file = fixture("reference_standard.nam");
        file["config"]["layers"][0]["dilations"][0] = json!(dilation);
        file
    };
    // Half the receptive-field ceiling. (The raw constructor, which allocates the
    // history and does not run a prewarm of that length.)
    let big = child(1 << 18);
    assert!(WaveNet::new(&parse(&big)).is_ok());
    assert_too_large(
        &parse(&sequential(vec![big; 9])),
        "nine children past the budget",
    );

    // And a child that is too large on its own is refused as it is anywhere else,
    // in a chain, and in a chain in a chain.
    for shift in [63, 62, 40] {
        let huge = child(1 << shift);
        assert_too_large(
            &parse(&sequential(vec![fixture("linear_short.nam"), huge.clone()])),
            &format!("child dilation 2^{shift}"),
        );
        assert_too_large(
            &parse(&sequential(vec![sequential(vec![huge])])),
            &format!("grandchild dilation 2^{shift}"),
        );
    }
}

#[test]
fn a_long_chain_of_small_children_loads() {
    // Nothing caps the number of children but the file itself: each one is a whole
    // model that the file has to spell out, and costs a fixed amount to build.
    // Two thousand two-tap averagers, each a delay of half a sample.
    let averager = json!({
        "version": "0.5.4", "architecture": "Linear",
        "config": { "receptive_field": 2, "bias": false },
        "weights": [0.5, 0.5],
    });
    let chain = sequential(vec![averager; 2000]);
    let mut model = Model::from_nam(&parse(&chain)).expect("2000 children");
    assert_eq!(model.receptive_field(), 2001);
    // None of them has state of its own to settle, so the chain's receptive field is
    // the whole of its prewarm length.
    assert_eq!(model.prewarm_samples(), 2001);
    // A steady input comes out as itself once it has passed through all of them.
    let mut io = vec![0.25_f32; 2100];
    model.process_buffer(&mut io);
    assert!((io[2099] - 0.25).abs() < 1e-5, "got {}", io[2099]);
}

#[test]
fn chains_nested_past_the_parser_s_depth_are_a_json_error_not_a_stack_overflow() {
    // `serde_json` stops at 128 levels of nesting, and each Sequential is three of
    // them (the file, its config, the list of models). So about forty deep is as
    // far as a file can go, which is what keeps every recursive walk of the parsed
    // file shallow. Far past it, and a long way past it:
    for depth in [50, 100_000] {
        let text = [
            r#"{"version":"0.7.0","architecture":"Sequential","config":{"models":["#.repeat(depth),
            fixture("linear_short.nam").to_string(),
            r#"]},"weights":[],"sample_rate":48000}"#.repeat(depth),
        ]
        .concat();
        let err = NamModel::from_json_str(&text).expect_err("too deep");
        assert!(matches!(err, Error::Json(_)), "depth {depth}: {err:?}");
    }

    // Thirty deep is inside it, and loads.
    let mut file = fixture("linear_short.nam");
    for _ in 0..30 {
        file = sequential(vec![file]);
    }
    let model = Model::from_nam(&parse(&file)).expect("thirty deep");
    assert_eq!(model.receptive_field(), 61);
}
