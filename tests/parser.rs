//! Tests for `.nam` file parsing (the on-disk format → [`NamModel`]).

use nam_rs::{ActivationSpec, ModelConfig, NamModel, SlimmableConfig, DEFAULT_SAMPLE_RATE};
use nam_rs::{Error, Model};

fn build_fixture(name: &str) -> Result<Model, Error> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let json = std::fs::read_to_string(path).expect("read fixture");
    let model = NamModel::from_json_str(&json)?;
    Model::from_nam(&model)
}

#[test]
fn a2_feature_test_model_is_rejected_not_run() {
    // wavenet_a2_feature_test.nam (wavenet_a2_max.nam before NAM Core v0.6.0) carries
    // bottleneck/FiLM/groups/dict-activation etc.
    // It must error cleanly (UnsupportedFeature or WeightCountMismatch), never panic.
    match build_fixture("wavenet_a2_feature_test.nam") {
        Err(Error::UnsupportedFeature(_))
        | Err(Error::WeightCountMismatch { .. })
        | Err(Error::UnsupportedActivation(_)) => {}
        other => panic!("expected a clean rejection, got {other:?}"),
    }
}

#[test]
fn mono_condition_dsp_is_supported_not_blanket_guarded() {
    // condition_dsp is no longer a blanket-guarded feature. A *mono* condition_dsp
    // (`condition_size == 1`) builds and runs — full forward parity is covered by the
    // parity suite's `condition_dsp_matches_namcore_oracle`. It must build with no
    // error at all (not merely avoid a "condition_dsp"-worded one).
    let mut m = build_fixture("condition_dsp_mono.nam").expect("mono condition_dsp must build");
    let mut buf = vec![0.1_f32; 256];
    m.process_buffer(&mut buf); // must not panic
}

#[test]
fn multi_channel_condition_dsp_builds_and_runs() {
    // A multi-channel-output condition_dsp is now supported: the NAMCore
    // `wavenet_condition_dsp.nam` example feeds arrays with `condition_size == 3`, fed by
    // a nested WaveNet emitting 3 output channels. It must BUILD and RUN (the N rows of
    // the nested model become the N-wide conditioning) — never reject, never panic.
    // Steady-state parity vs the oracle is covered by the parity suite.
    let mut m =
        build_fixture("wavenet_condition_dsp.nam").expect("multi-channel condition_dsp must build");
    let mut buf = vec![0.1_f32; 256];
    m.process_buffer(&mut buf); // must not panic
}

#[test]
fn slimmable_wavenet_still_builds_and_runs() {
    // The benign `slimmable` training key must NOT trip the guard.
    let mut m = build_fixture("slimmable_wavenet.nam").expect("should build");
    let mut buf = vec![0.1_f32; 64];
    m.process_buffer(&mut buf); // must not panic
}

fn first_array_head_dilation(name: &str) -> usize {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let model = NamModel::from_file(path).expect("parse fixture");
    match &model.config {
        ModelConfig::WaveNet(cfg) => cfg.layers[0].head_dilation,
        other => panic!("{name}: expected a WaveNet, got {other:?}"),
    }
}

#[test]
fn head_dilation_is_read_from_the_nested_head_and_defaults_to_one() {
    // `a2_head_dilation.nam` sets the key. `conv_head.nam` has a nested `head` block
    // without it, and `reference.nam` has the A1 form with no `head` block at all.
    assert_eq!(first_array_head_dilation("a2_head_dilation.nam"), 3);
    assert_eq!(first_array_head_dilation("conv_head.nam"), 1);
    assert_eq!(first_array_head_dilation("reference.nam"), 1);
}

/// A minimal but structurally-valid WaveNet `.nam`, with `sample_rate` omitted.
const MINIMAL_WAVENET: &str = r#"{
    "version": "0.5.4",
    "architecture": "WaveNet",
    "config": {
        "layers": [
            {
                "input_size": 1,
                "condition_size": 1,
                "channels": 2,
                "head_size": 1,
                "kernel_size": 3,
                "dilations": [1, 2],
                "activation": "Tanh",
                "gated": false,
                "head_bias": false
            }
        ],
        "head": null,
        "head_scale": 0.5
    },
    "weights": [0.1, -0.2, 0.3]
}"#;

#[test]
fn parses_minimal_wavenet_config() {
    let model = NamModel::from_json_str(MINIMAL_WAVENET).expect("should parse");

    assert_eq!(model.version, "0.5.4");
    assert_eq!(model.architecture, "WaveNet");
    let cfg = match &model.config {
        ModelConfig::WaveNet(c) => c,
        other => panic!("expected WaveNet config, got {other:?}"),
    };
    let layers = &cfg.layers;
    assert_eq!(layers.len(), 1);
    let layer = &layers[0];
    assert_eq!(layer.channels, 2);
    assert_eq!(layer.kernel_sizes[0], 3);
    assert_eq!(layer.dilations, vec![1, 2]);
    assert!(
        matches!(&layer.activations[0], nam_rs::ActivationSpec::Named { name, negative_slope: None, .. } if name == "Tanh"),
        "got {:?}",
        layer.activations[0]
    );
    assert!(!matches!(
        layer.gating_modes[0],
        nam_rs::GatingMode::Gated | nam_rs::GatingMode::Blended
    ));
    assert!(!layer.head_bias);

    assert!((cfg.head_scale - 0.5).abs() < 1e-9);
    assert_eq!(model.weights, vec![0.1_f32, -0.2, 0.3]);
}

#[test]
fn sample_rate_defaults_to_48k_when_absent() {
    let model = NamModel::from_json_str(MINIMAL_WAVENET).expect("should parse");
    assert!(model.sample_rate.is_none());
    assert!((model.expected_sample_rate() - DEFAULT_SAMPLE_RATE).abs() < 1e-9);
}

#[test]
fn sample_rate_is_read_when_present() {
    let json = MINIMAL_WAVENET.replace(
        "\"weights\": [0.1, -0.2, 0.3]",
        "\"sample_rate\": 44100.0, \"weights\": [0.1, -0.2, 0.3]",
    );
    let model = NamModel::from_json_str(&json).expect("should parse");
    assert!((model.expected_sample_rate() - 44100.0).abs() < 1e-9);
}

#[test]
fn rejects_malformed_json() {
    assert!(NamModel::from_json_str("{ not json").is_err());
}

#[test]
fn rejects_wrong_typed_config_field() {
    // A config field with the wrong JSON type must fail to parse, not panic.
    let json = MINIMAL_WAVENET.replace("\"channels\": 2", "\"channels\": \"lots\"");
    assert!(NamModel::from_json_str(&json).is_err());
}

/// A WaveNet file carrying NAM's metadata block (keys taken from a real .nam).
const WITH_METADATA: &str = r#"{
    "version": "0.5.4",
    "architecture": "WaveNet",
    "config": {
        "layers": [{
            "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
            "kernel_size": 1, "dilations": [1], "activation": "ReLU",
            "gated": false, "head_bias": false
        }],
        "head": null, "head_scale": 1.0
    },
    "weights": [1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
    "metadata": {
        "loudness": -20.02, "input_level_dbu": 18.3, "output_level_dbu": 12.3,
        "gain": 0.824, "name": "Test", "modeled_by": "somebody",
        "gear_make": "Marshall", "gear_model": "JMP-50", "gear_type": "amp",
        "tone_type": "overdrive", "trainer": "TONE3000",
        "date": {"year": 2026, "month": 5, "day": 15,
                 "hour": 18, "minute": 45, "second": 6}
    }
}"#;

#[test]
fn parses_loudness_and_calibration_metadata() {
    let m = NamModel::from_json_str(WITH_METADATA).expect("parse");
    // Compare with a tolerance, not `assert_eq!`: these parse f64 -> f32, so an exact
    // bit-match isn't guaranteed across platforms/serde versions.
    let approx = |got: Option<f32>, want: f32| (got.expect("present") - want).abs() < 1e-4;
    assert!(approx(m.loudness(), -20.02));
    assert!(approx(m.input_level_dbu(), 18.3));
    assert!(approx(m.output_level_dbu(), 12.3));
}

#[test]
fn metadata_typed_parses_all_fields_in_one_call() {
    let m = NamModel::from_json_str(WITH_METADATA).expect("parse");
    let md = m.metadata_typed();
    let approx = |got: Option<f32>, want: f32| (got.expect("present") - want).abs() < 1e-4;
    assert!(approx(md.loudness, -20.02));
    assert!(approx(md.input_level_dbu, 18.3));
    assert!(approx(md.output_level_dbu, 12.3));
}

#[test]
fn metadata_absent_yields_none() {
    // MINIMAL_WAVENET has no metadata block at all.
    let m = NamModel::from_json_str(MINIMAL_WAVENET).expect("parse");
    assert_eq!(m.loudness(), None);
    assert_eq!(m.input_level_dbu(), None);
    assert_eq!(m.output_level_dbu(), None);
}

#[test]
fn unrelated_metadata_keys_are_ignored() {
    // Swap the calibration keys for ones nam-rs knows nothing about: the unknown keys
    // must be skipped silently rather than failing the parse.
    let json = WITH_METADATA.replace(
        "\"loudness\": -20.02, \"input_level_dbu\": 18.3, \"output_level_dbu\": 12.3,",
        "\"some_future_key\": 1, \"another\": {\"nested\": true},",
    );
    let m = NamModel::from_json_str(&json).expect("parse");
    assert_eq!(m.loudness(), None);
    assert_eq!(m.input_level_dbu(), None);
    assert_eq!(m.output_level_dbu(), None);
    // ...while the keys that *are* known still come through.
    assert_eq!(m.metadata_typed().name.as_deref(), Some("Test"));
}

#[test]
fn parses_descriptive_metadata() {
    let md = NamModel::from_json_str(WITH_METADATA)
        .expect("parse")
        .metadata_typed();
    assert_eq!(md.name.as_deref(), Some("Test"));
    assert_eq!(md.modeled_by.as_deref(), Some("somebody"));
    assert_eq!(md.gear_make.as_deref(), Some("Marshall"));
    assert_eq!(md.gear_model.as_deref(), Some("JMP-50"));
    assert_eq!(md.gear_type.as_deref(), Some("amp"));
    assert_eq!(md.tone_type.as_deref(), Some("overdrive"));
    assert_eq!(md.trainer.as_deref(), Some("TONE3000"));
    assert!((md.gain.expect("gain") - 0.824).abs() < 1e-4);

    let date = md.date.expect("date");
    assert_eq!(
        (
            date.year,
            date.month,
            date.day,
            date.hour,
            date.minute,
            date.second
        ),
        (2026, 5, 15, 18, 45, 6)
    );
}

/// `gear_type` and `tone_type` are `String`, not enums, on purpose: files in the wild
/// carry values outside NAM's own enums (TONE3000 writes `"full-rig"` and
/// `"T3K-Null"`). A typed enum would reject those files outright.
#[test]
fn nonstandard_gear_and_tone_types_still_parse() {
    let json = WITH_METADATA
        .replace("\"gear_type\": \"amp\"", "\"gear_type\": \"full-rig\"")
        .replace(
            "\"tone_type\": \"overdrive\"",
            "\"tone_type\": \"T3K-Null\"",
        );
    let md = NamModel::from_json_str(&json)
        .expect("parse")
        .metadata_typed();
    assert_eq!(md.gear_type.as_deref(), Some("full-rig"));
    assert_eq!(md.tone_type.as_deref(), Some("T3K-Null"));
}

/// Real files write explicit JSON `null` for absent calibration levels, and write
/// integers where the schema says float. Both must parse as cleanly as an absent key.
///
/// Note this passes with or without the `lenient` deserializer — plain
/// `#[serde(default)] Option<T>` already handles nulls and integer-valued floats. It
/// is a regression test for that baseline, *not* coverage of `lenient`; the shapes
/// `lenient` actually exists for are covered by the two tests below.
#[test]
fn null_and_integer_metadata_values_parse() {
    let json = WITH_METADATA.replace(
        "\"input_level_dbu\": 18.3, \"output_level_dbu\": 12.3,",
        "\"input_level_dbu\": null, \"output_level_dbu\": 14,",
    );
    let md = NamModel::from_json_str(&json)
        .expect("parse")
        .metadata_typed();
    assert_eq!(md.input_level_dbu, None);
    assert!((md.output_level_dbu.expect("present") - 14.0).abs() < 1e-4);
}

/// One field with an unexpected shape must not take the rest of the block down with
/// it. `Metadata` is parsed in one `from_value` call that falls back to `Default` on
/// error, so without per-field leniency a single junk value would silently erase
/// every other field — including the calibration numbers the DSP path cares about.
#[test]
fn one_malformed_field_does_not_discard_the_others() {
    let json = WITH_METADATA.replace(
        "\"date\": {\"year\": 2026, \"month\": 5, \"day\": 15,\n                 \"hour\": 18, \"minute\": 45, \"second\": 6}",
        "\"date\": \"last Tuesday\"",
    );
    assert!(json.contains("last Tuesday"), "replacement must apply");

    let md = NamModel::from_json_str(&json)
        .expect("parse")
        .metadata_typed();
    assert_eq!(md.date, None, "the malformed field itself yields None");
    // ...and everything else survives.
    assert!((md.loudness.expect("loudness") - -20.02).abs() < 1e-4);
    assert_eq!(md.gear_type.as_deref(), Some("amp"));
    assert_eq!(md.name.as_deref(), Some("Test"));
}

/// The other shapes `lenient` exists for: a scalar field holding the wrong JSON type.
/// Without per-field leniency either of these would fail the whole `from_value` call
/// and, via `metadata_typed`'s fallback to `Default`, silently erase the calibration
/// numbers the DSP path depends on.
#[test]
fn wrong_typed_scalar_fields_cost_only_themselves() {
    // A number where a string belongs, and a string where a number belongs.
    let json = WITH_METADATA
        .replace("\"gear_type\": \"amp\"", "\"gear_type\": 5")
        .replace("\"loudness\": -20.02", "\"loudness\": \"quite loud\"");
    let md = NamModel::from_json_str(&json)
        .expect("parse")
        .metadata_typed();

    assert_eq!(md.gear_type, None, "the malformed field itself yields None");
    assert_eq!(md.loudness, None, "the malformed field itself yields None");
    // The neighbours are untouched — including the other calibration levels.
    assert!((md.input_level_dbu.expect("input level") - 18.3).abs() < 1e-4);
    assert!((md.output_level_dbu.expect("output level") - 12.3).abs() < 1e-4);
    assert_eq!(md.name.as_deref(), Some("Test"));
    assert_eq!(md.tone_type.as_deref(), Some("overdrive"));
    assert!(md.date.is_some());
    // A `gear_type` that failed to parse is unknown, never a guess.
    assert_eq!(md.includes_cab(), None);
}

#[test]
fn includes_cab_classifies_known_gear_types() {
    let with_gear = |gear: &str| {
        let json =
            WITH_METADATA.replace("\"gear_type\": \"amp\"", &format!("\"gear_type\": {gear}"));
        NamModel::from_json_str(&json)
            .expect("parse")
            .includes_cab()
    };

    // Speaker/cab in the signal chain. NAM's vocabulary...
    for gear in ["\"amp_cab\"", "\"amp_pedal_cab\""] {
        assert_eq!(with_gear(gear), Some(true), "{gear} should report a cab");
    }
    // ...and TONE3000's, which hyphenates. `full-rig` is documented by TONE3000 as
    // an alias for `amp-cab`, and `ir` is a directly captured cab response.
    for gear in ["\"amp-cab\"", "\"cab\"", "\"full-rig\"", "\"ir\""] {
        assert_eq!(with_gear(gear), Some(true), "{gear} should report a cab");
    }
    // Gear that stops before the speaker, from both vocabularies.
    for gear in [
        "\"amp\"",
        "\"preamp\"",
        "\"pedal\"",
        "\"pedal_amp\"",
        "\"outboard\"",
        "\"space\"",
    ] {
        assert_eq!(with_gear(gear), Some(false), "{gear} should report no cab");
    }
    // Case, surrounding whitespace, and `-` vs `_` are not significant, so the two
    // spellings of every cross-vocabulary value agree.
    assert_eq!(with_gear("\"  AMP_CAB \""), Some(true));
    assert_eq!(with_gear("\"full_rig\""), with_gear("\"full-rig\""));
    assert_eq!(with_gear("\"amp_cab\""), with_gear("\"amp-cab\""));

    // An unrecognised or absent value is "unknown", never a guess. NAM's `studio`
    // is undocumented and reads both ways; TONE3000's `experimental` promises
    // nothing about the chain. Both stay unknown on purpose.
    assert_eq!(with_gear("\"studio\""), None);
    assert_eq!(with_gear("\"experimental\""), None);
    assert_eq!(with_gear("\"something-new\""), None);
    assert_eq!(with_gear("null"), None);

    // `cab` is matched as a whole `_`-separated token, never a substring: these contain
    // "cab" while meaning something else entirely. A false `Some(true)` is the
    // dangerous direction — it tells the caller to drop an IR the model needs.
    for gear in ["\"cabless\"", "\"cable\"", "\"cabaret\""] {
        assert_eq!(with_gear(gear), None, "{gear} must not read as a cab");
    }
    // ...but an unseen spelling that does name a cab component still classifies,
    // without needing a new match arm.
    assert_eq!(with_gear("\"pedal_amp_cab\""), Some(true));
    // Documented limit of the token rule: a *negated* spelling still reads as
    // cab-inclusive, since `cab` is one of its tokens. No vendor forms values this
    // way, and sniffing for negation in free text is the guesswork this function
    // exists to avoid — so the behaviour is pinned here rather than defended against.
    assert_eq!(with_gear("\"amp_no_cab\""), Some(true));
    assert_eq!(
        NamModel::from_json_str(MINIMAL_WAVENET)
            .expect("parse")
            .includes_cab(),
        None
    );
}

const MINIMAL_LSTM: &str = r#"{
    "version": "0.5.4",
    "architecture": "LSTM",
    "config": { "input_size": 1, "hidden_size": 8, "num_layers": 1 },
    "weights": [0.0],
    "sample_rate": 44100.0
}"#;

#[test]
fn parses_lstm_config() {
    let m = NamModel::from_json_str(MINIMAL_LSTM).expect("parse LSTM");
    assert_eq!(m.architecture, "LSTM");
    match &m.config {
        ModelConfig::Lstm(c) => {
            assert_eq!(c.input_size, 1);
            assert_eq!(c.hidden_size, 8);
            assert_eq!(c.num_layers, 1);
        }
        other => panic!("expected Lstm config, got {other:?}"),
    }
    assert_eq!(m.expected_sample_rate(), 44100.0);
}

/// A Linear file as the Python trainer exports it: `receptive_field` and `bias`,
/// with the taps and then the bias in `weights`.
const MINIMAL_LINEAR: &str = r#"{
    "version": "0.5.4",
    "architecture": "Linear",
    "config": { "receptive_field": 4, "bias": true },
    "weights": [1.0, 2.0, 3.0, 4.0, 0.5],
    "sample_rate": 44100
}"#;

#[test]
fn parses_linear_config() {
    let m = NamModel::from_json_str(MINIMAL_LINEAR).expect("parse Linear");
    assert_eq!(m.architecture, "Linear");
    match &m.config {
        ModelConfig::Linear(c) => {
            assert_eq!(c.receptive_field, 4);
            assert!(c.bias);
            // Left out of the file, the channel counts are 1, as in NAM Core.
            assert_eq!((c.in_channels, c.out_channels), (1, 1));
        }
        other => panic!("expected Linear config, got {other:?}"),
    }
    assert_eq!(m.weights.len(), 5);
    assert_eq!(m.expected_sample_rate(), 44100.0);
}

#[test]
fn linear_channel_counts_and_unknown_keys_parse() {
    // NAM Core v0.6.0 reads `in_channels` and `out_channels`, and an `implementation`
    // hint that picks its convolution. The counts are kept for `Linear::new` to
    // judge; the hint is not modelled and must not get in the way.
    let json = MINIMAL_LINEAR.replace(
        r#""bias": true"#,
        r#""bias": true, "in_channels": 1, "out_channels": 2, "implementation": "fft""#,
    );
    let m = NamModel::from_json_str(&json).expect("parse Linear");
    match &m.config {
        ModelConfig::Linear(c) => assert_eq!((c.in_channels, c.out_channels), (1, 2)),
        other => panic!("expected Linear config, got {other:?}"),
    }
}

#[test]
fn linear_config_missing_a_required_key_is_a_json_error() {
    // NAM Core refuses a Linear config without `receptive_field` or `bias` too.
    for missing in [r#"{ "bias": true }"#, r#"{ "receptive_field": 4 }"#] {
        let json = MINIMAL_LINEAR.replace(r#"{ "receptive_field": 4, "bias": true }"#, missing);
        assert!(
            matches!(NamModel::from_json_str(&json), Err(Error::Json(_))),
            "config {missing}"
        );
    }
}

#[test]
fn wavenet_config_still_parses_through_enum() {
    let m = NamModel::from_json_str(MINIMAL_WAVENET).expect("parse");
    match &m.config {
        ModelConfig::WaveNet(c) => assert_eq!(c.layers.len(), 1),
        other => panic!("expected WaveNet config, got {other:?}"),
    }
}

#[test]
fn unknown_architecture_returns_unsupported_architecture() {
    let json = MINIMAL_WAVENET.replace("\"WaveNet\"", "\"Transformer\"");
    let err = NamModel::from_json_str(&json).unwrap_err();
    assert!(matches!(
        err,
        Error::UnsupportedArchitecture(architecture) if architecture == "Transformer"
    ));
}

/// Builds a WaveNet config JSON with the given raw `activation` snippet.
fn wavenet_with_activation(activation_json: &str) -> String {
    format!(
        r#"{{"version":"0.7.0","architecture":"WaveNet","config":{{"layers":[{{
            "input_size":1,"condition_size":1,"channels":1,"head_size":1,
            "kernel_size":1,"dilations":[1],"activation":{activation_json},
            "gated":false,"head_bias":false}}],"head":null,"head_scale":1.0}},
            "weights":[1.0,2.0,0.0,0.0,1.0,0.0,1.0,1.0]}}"#
    )
}

fn first_layer_activation(json: &str) -> ActivationSpec {
    let m = NamModel::from_json_str(json).expect("parse");
    match &m.config {
        ModelConfig::WaveNet(c) => c.layers[0].activations[0].clone(),
        other => panic!("expected WaveNet, got {other:?}"),
    }
}

#[test]
fn activation_bare_string_parses() {
    let a = first_layer_activation(&wavenet_with_activation(r#""LeakyReLU""#));
    assert!(
        matches!(a, ActivationSpec::Named { name, negative_slope: None, .. } if name == "LeakyReLU")
    );
}

#[test]
fn activation_dict_default_slope_parses() {
    let a = first_layer_activation(&wavenet_with_activation(r#"{"type":"LeakyReLU"}"#));
    assert!(
        matches!(a, ActivationSpec::Named { name, negative_slope: None, .. } if name == "LeakyReLU")
    );
}

#[test]
fn activation_dict_explicit_slope_parses() {
    let a = first_layer_activation(&wavenet_with_activation(
        r#"{"type":"LeakyReLU","negative_slope":0.1}"#,
    ));
    match a {
        ActivationSpec::Named {
            name,
            negative_slope: Some(s),
            ..
        } => {
            assert_eq!(name, "LeakyReLU");
            assert!((s - 0.1).abs() < 1e-6);
        }
        other => panic!("expected Named with slope, got {other:?}"),
    }
}

#[test]
fn activation_list_form_broadcasts_per_layer() {
    // A per-layer activation list (length == dilations.len()) now parses successfully.
    // `wavenet_with_activation` has one dilation, so a one-element list is valid.
    let a = first_layer_activation(&wavenet_with_activation(r#"["ReLU"]"#));
    assert!(
        matches!(a, ActivationSpec::Named { ref name, .. } if name == "ReLU"),
        "got {a:?}"
    );
}

#[test]
fn activation_dict_without_type_is_unsupported() {
    let a = first_layer_activation(&wavenet_with_activation(r#"{"negative_slope":0.01}"#));
    assert!(matches!(a, ActivationSpec::Unsupported(_)));
}

#[test]
fn activation_dict_non_numeric_slope_is_unsupported() {
    // A present-but-malformed `negative_slope` (here a string) must be rejected, not
    // silently treated as the 0.01 default — consistent with the crate's fail-loud
    // handling of unmodeled activation shapes.
    let a = first_layer_activation(&wavenet_with_activation(
        r#"{"type":"LeakyReLU","negative_slope":"0.1"}"#,
    ));
    assert!(matches!(a, ActivationSpec::Unsupported(_)));
}

#[test]
fn activation_dict_null_slope_uses_default() {
    // An explicit null slope means "no value" → runtime default, like an absent key.
    let a = first_layer_activation(&wavenet_with_activation(
        r#"{"type":"LeakyReLU","negative_slope":null}"#,
    ));
    assert!(
        matches!(a, ActivationSpec::Named { name, negative_slope: None, .. } if name == "LeakyReLU")
    );
}

#[test]
fn parses_slimmable_container() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/slimmable_container.nam");
    let json = std::fs::read_to_string(path).expect("read container");
    let m = NamModel::from_json_str(&json).expect("parse container");
    assert_eq!(m.architecture, "SlimmableContainer");
    let cfg: &SlimmableConfig = match &m.config {
        ModelConfig::Slimmable(c) => c,
        other => panic!("expected Slimmable config, got {other:?}"),
    };
    assert_eq!(cfg.submodels.len(), 3);
    // max_values are ascending [0.33, 0.66, 1.0].
    let maxes: Vec<f32> = cfg.submodels.iter().map(|s| s.max_value).collect();
    assert!((maxes[0] - 0.33).abs() < 1e-6);
    assert!((maxes[2] - 1.0).abs() < 1e-6);
    // Submodels are mixed architecture: [LSTM, WaveNet, WaveNet].
    assert_eq!(cfg.submodels[0].model.architecture, "LSTM");
    assert_eq!(cfg.submodels[1].model.architecture, "WaveNet");
    assert_eq!(cfg.submodels[2].model.architecture, "WaveNet");
}

#[test]
fn parses_sequential() {
    let m = NamModel::from_json_str(&fixture_json("sequential_three.nam").to_string())
        .expect("parse sequential");
    assert_eq!(m.architecture, "Sequential");
    assert!(
        m.weights.is_empty(),
        "the wrapper has no weights of its own"
    );
    let ModelConfig::Sequential(cfg) = &m.config else {
        panic!("expected Sequential config, got {:?}", m.config);
    };
    // Each child is a whole file: its own architecture, version, config and weights.
    let architectures: Vec<&str> = cfg.models.iter().map(|c| c.architecture.as_str()).collect();
    assert_eq!(architectures, ["WaveNet", "LSTM", "Linear"]);
    assert!(cfg.models.iter().all(|child| !child.weights.is_empty()));
    assert!(matches!(cfg.models[0].config, ModelConfig::WaveNet(_)));
    assert_eq!(cfg.models[2].version, "0.5.4");

    // Children nest: a container and another Sequential.
    let m = NamModel::from_json_str(&fixture_json("sequential_nested.nam").to_string())
        .expect("parse nested sequential");
    let ModelConfig::Sequential(cfg) = &m.config else {
        panic!("expected Sequential config, got {:?}", m.config);
    };
    assert!(matches!(cfg.models[0].config, ModelConfig::Slimmable(_)));
    let ModelConfig::Sequential(inner) = &cfg.models[1].config else {
        panic!(
            "expected a nested Sequential, got {:?}",
            cfg.models[1].config
        );
    };
    assert_eq!(inner.models.len(), 2);
}

#[test]
fn the_sequential_architecture_name_is_case_sensitive() {
    let mut file = fixture_json("sequential_wavenet_linear.nam");
    file["architecture"] = "sequential".into();
    assert!(matches!(
        NamModel::from_json_str(&file.to_string()),
        Err(Error::UnsupportedArchitecture(a)) if a == "sequential"
    ));
}

#[test]
fn a_sequential_without_a_list_of_models_is_a_json_error() {
    for (label, models) in [
        ("missing", None),
        ("null", Some(serde_json::Value::Null)),
        ("an object", Some(serde_json::json!({"a": 1}))),
        ("a number", Some(serde_json::json!(3))),
    ] {
        let mut file = fixture_json("sequential_wavenet_linear.nam");
        let config = file["config"].as_object_mut().unwrap();
        match models {
            Some(models) => config.insert("models".into(), models),
            None => config.remove("models"),
        };
        let err = assert_every_loader_agrees(
            &format!("sequential_models_{}", label.replace(' ', "_")),
            &file.to_string(),
        )
        .expect_err(label);
        assert!(matches!(err, Error::Json(_)), "{label}: {err:?}");
    }
}

#[test]
fn a_sequential_child_that_is_not_a_complete_model_is_a_json_error_that_says_so() {
    // NAM Core: "each child must be a complete NAM model with version, architecture,
    // config, and weights".
    let incomplete = |label: &str, file: &serde_json::Value| {
        let err = NamModel::from_json_str(&file.to_string()).expect_err(label);
        assert!(matches!(err, Error::Json(_)), "{label}: {err:?}");
        let message = err.to_string();
        assert!(
            message.contains("Sequential child 1 is not a complete model"),
            "{label}: {message}"
        );
    };
    for key in ["version", "architecture", "config", "weights"] {
        let mut file = fixture_json("sequential_wavenet_linear.nam");
        file["config"]["models"][1]
            .as_object_mut()
            .unwrap()
            .remove(key);
        incomplete(key, &file);
    }
    let mut file = fixture_json("sequential_wavenet_linear.nam");
    file["config"]["models"][1] = serde_json::json!(3);
    incomplete("not an object", &file);
}

#[test]
fn the_older_sequential_layout_is_refused() {
    // What trainers wrote before NAM Core read the architecture: each child is a
    // bare config, with no architecture of its own, and every child's weights are
    // concatenated at the top level. NAM Core refuses it, and so does the parser.
    let new = fixture_json("sequential_wavenet_linear.nam");
    let children = new["config"]["models"].as_array().unwrap();
    let weights: Vec<serde_json::Value> = children
        .iter()
        .flat_map(|child| child["weights"].as_array().unwrap().clone())
        .collect();
    let configs: Vec<serde_json::Value> = children
        .iter()
        .map(|child| child["config"].clone())
        .collect();
    let mut old = new.clone();
    old["config"]["models"] = configs.into();
    old["weights"] = weights.into();

    let err = assert_every_loader_agrees("sequential_old_layout", &old.to_string())
        .expect_err("the old layout");
    assert!(matches!(err, Error::Json(_)), "{err:?}");
    let message = err.to_string();
    assert!(
        message.contains("Sequential child 0 is not a complete model")
            && message.contains("bare child configs"),
        "{message}"
    );
}

#[test]
fn a_sequential_child_of_an_unknown_architecture_is_a_json_error_that_names_it() {
    // As for the other nested models: `UnsupportedArchitecture` is the file's own.
    let mut file = fixture_json("sequential_wavenet_linear.nam");
    file["config"]["models"][0]["architecture"] = "ConvNet".into();
    let err = NamModel::from_json_str(&file.to_string()).expect_err("ConvNet child");
    assert!(matches!(err, Error::Json(_)), "{err:?}");
    assert!(err.to_string().contains("ConvNet"), "{err}");
}

/// The real downloaded A2 captures (gitignored for licensing) must now PARSE
/// cleanly (the `missing field head_size` bug is fixed) and, until the forward-pass
/// phases land, be rejected at build time with a clear UnsupportedFeature — never a
/// parse error, never a panic. Skips when the files are absent (e.g. CI).
#[test]
fn real_a2_captures_parse_and_are_cleanly_guarded() {
    use nam_rs::{Error, Model, NamModel};
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    let mut checked = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("nam") {
            continue;
        }
        let json = std::fs::read_to_string(&path).unwrap();
        let model = NamModel::from_json_str(&json)
            .unwrap_or_else(|e| panic!("{:?} failed to PARSE: {e}", path.file_name().unwrap()));
        match Model::from_nam(&model) {
            Ok(_) | Err(Error::UnsupportedFeature(_)) => {}
            Err(other) => panic!(
                "{:?}: unexpected error {other:?}",
                path.file_name().unwrap()
            ),
        }
        checked += 1;
    }
    eprintln!("real A2 capture smoke: checked {checked} file(s)");
}

/// The typed [`Metadata`] schema must match what real files actually write. Every key
/// we claim to type has to survive the parse: a misspelled field name or a wrong Rust
/// type would otherwise be swallowed by the lenient parser into a silent `None`,
/// which no synthetic-JSON test would catch. Skips when the files are absent (CI).
#[test]
fn real_captures_metadata_matches_the_typed_schema() {
    use nam_rs::NamModel;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/examples");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    let mut checked = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("nam") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let model = NamModel::from_json_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let md = model.metadata_typed();
        let Some(raw) = model.metadata.as_ref().and_then(|v| v.as_object()) else {
            continue;
        };

        // A string in the file must arrive as a string in the struct...
        for (key, got) in [
            ("name", &md.name),
            ("modeled_by", &md.modeled_by),
            ("gear_make", &md.gear_make),
            ("gear_model", &md.gear_model),
            ("gear_type", &md.gear_type),
            ("tone_type", &md.tone_type),
            ("trainer", &md.trainer),
        ] {
            if let Some(want) = raw.get(key).and_then(|v| v.as_str()) {
                assert_eq!(got.as_deref(), Some(want), "{name}: metadata.{key} lost");
            }
        }
        // ...a number as a number (real files write bare integers for the levels)...
        for (key, got) in [
            ("loudness", md.loudness),
            ("gain", md.gain),
            ("input_level_dbu", md.input_level_dbu),
            ("output_level_dbu", md.output_level_dbu),
        ] {
            if let Some(want) = raw.get(key).and_then(|v| v.as_f64()) {
                let got = got.unwrap_or_else(|| panic!("{name}: metadata.{key} lost"));
                assert!(
                    (f64::from(got) - want).abs() < 1e-3,
                    "{name}: metadata.{key} = {got}, file says {want}"
                );
            }
        }
        // ...and the two nested blocks as themselves. Check every date component: a
        // month/day transposition in the struct is exactly the slip that would survive
        // a spot-check of year alone.
        if let Some(want) = raw.get("date").and_then(|v| v.as_object()) {
            let date = md
                .date
                .unwrap_or_else(|| panic!("{name}: metadata.date lost"));
            let got = [
                i64::from(date.year),
                i64::from(date.month),
                i64::from(date.day),
                i64::from(date.hour),
                i64::from(date.minute),
                i64::from(date.second),
            ];
            for (component, got) in ["year", "month", "day", "hour", "minute", "second"]
                .into_iter()
                .zip(got)
            {
                assert_eq!(
                    got,
                    want[component].as_i64().unwrap(),
                    "{name}: metadata.date.{component}"
                );
            }
        }
        // `Option<Value>` maps an explicit JSON `null` to `None`, so compare against
        // "present and non-null" rather than mere key presence.
        let training_in_file = raw.get("training").is_some_and(|v| !v.is_null());
        assert_eq!(
            training_in_file,
            md.training.is_some(),
            "{name}: metadata.training lost"
        );

        eprintln!(
            "  {name}: gear_type={:?} includes_cab={:?}",
            md.gear_type,
            model.includes_cab()
        );
        checked += 1;
    }
    eprintln!("real capture metadata: checked {checked} file(s)");
}

// --- Loaders: `from_file`, `from_json_str`, `from_slice`, `from_reader` ---
//
// All four must behave identically on the same input: a caller's choice of loader
// reflects only what form the `.nam` arrived in, never what happens to it.

fn fixture_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Writes `bytes` to a scratch file for the `from_file` leg. `name` must be unique
/// per call site: tests run in parallel and share the directory.
fn scratch_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, bytes).expect("write scratch file");
    path
}

/// `NamModel` and `Error` are not `PartialEq`; their `Debug` output is a faithful
/// stand-in, and for a JSON error it includes the message, line and column.
fn outcome(result: Result<NamModel, Error>) -> String {
    match result {
        Ok(model) => format!("Ok({model:?})"),
        Err(err) => format!("Err({err:?})"),
    }
}

/// Runs every loader over the same JSON text, asserts each one agrees with
/// `from_json_str`, and returns the `from_json_str` result they all matched.
fn assert_every_loader_agrees(label: &str, json: &str) -> Result<NamModel, Error> {
    let want = outcome(NamModel::from_json_str(json));

    let got = outcome(NamModel::from_slice(json.as_bytes()));
    assert_eq!(
        got, want,
        "{label}: from_slice disagrees with from_json_str"
    );

    let got = outcome(NamModel::from_reader(json.as_bytes()));
    assert_eq!(
        got, want,
        "{label}: from_reader disagrees with from_json_str"
    );

    let path = scratch_file(&format!("loader_agreement_{label}.nam"), json.as_bytes());
    let got = outcome(NamModel::from_file(&path));
    assert_eq!(got, want, "{label}: from_file disagrees with from_json_str");

    NamModel::from_json_str(json)
}

#[test]
fn from_slice_parses_a_nam_file_from_bytes() {
    let bytes = std::fs::read(fixture_path("reference.nam")).expect("read fixture");
    let model = NamModel::from_slice(&bytes).expect("parse from bytes");

    assert_eq!(model.architecture, "WaveNet");
    assert!(!model.weights.is_empty());
    let text = std::str::from_utf8(&bytes).expect("fixture is UTF-8");
    assert_eq!(
        outcome(Ok(model)),
        outcome(NamModel::from_json_str(text)),
        "from_slice must build the same model as from_json_str"
    );
}

#[test]
fn from_reader_parses_a_nam_file_from_a_reader() {
    let path = fixture_path("reference_lstm.nam");
    let file = std::fs::File::open(&path).expect("open fixture");
    let model = NamModel::from_reader(file).expect("parse from reader");

    assert_eq!(model.architecture, "LSTM");
    let text = std::fs::read_to_string(&path).expect("read fixture");
    assert_eq!(
        outcome(Ok(model)),
        outcome(NamModel::from_json_str(&text)),
        "from_reader must build the same model as from_json_str"
    );
}

#[test]
fn from_reader_accepts_a_borrowed_reader() {
    // `&mut R` is itself a reader, so a caller can keep ownership of theirs.
    let mut cursor = std::io::Cursor::new(MINIMAL_WAVENET.as_bytes());
    let model = NamModel::from_reader(&mut cursor).expect("parse from &mut reader");
    assert_eq!(model.architecture, "WaveNet");
    assert_eq!(cursor.position(), MINIMAL_WAVENET.len() as u64);
}

/// Hands out at most one byte per `read`, as a slow socket might.
struct OneByteAtATime<'a>(&'a [u8]);

impl std::io::Read for OneByteAtATime<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match (self.0.split_first(), buf.first_mut()) {
            (Some((&byte, rest)), Some(slot)) => {
                *slot = byte;
                self.0 = rest;
                Ok(1)
            }
            _ => Ok(0),
        }
    }
}

#[test]
fn from_reader_survives_short_reads() {
    let model = NamModel::from_reader(OneByteAtATime(MINIMAL_WAVENET.as_bytes()))
        .expect("parse across short reads");
    assert_eq!(
        outcome(Ok(model)),
        outcome(NamModel::from_json_str(MINIMAL_WAVENET))
    );
}

#[test]
fn every_loader_parses_valid_input_identically() {
    for (label, json) in [
        ("valid_wavenet", MINIMAL_WAVENET),
        ("valid_lstm", MINIMAL_LSTM),
        ("valid_with_metadata", WITH_METADATA),
    ] {
        assert_every_loader_agrees(label, json).expect("valid input parses");
    }
}

#[test]
fn every_loader_returns_the_same_error_for_malformed_json() {
    let truncated = &MINIMAL_WAVENET[..MINIMAL_WAVENET.len() / 2];
    let wrong_type = MINIMAL_WAVENET.replace("\"channels\": 2", "\"channels\": \"lots\"");
    let missing_field = MINIMAL_WAVENET.replace("\"version\": \"0.5.4\",", "");
    let trailing = format!("{MINIMAL_WAVENET} trailing");
    // Not a string, so the architecture pre-check has nothing to name and the typed
    // parse reports it.
    let numeric_architecture = MINIMAL_WAVENET.replace("\"WaveNet\"", "7");

    for (label, json) in [
        ("not_json", "{ not json"),
        ("empty", ""),
        ("not_an_object", "[1, 2, 3]"),
        ("truncated", truncated),
        ("wrong_type", wrong_type.as_str()),
        ("missing_field", missing_field.as_str()),
        ("trailing", trailing.as_str()),
        ("numeric_architecture", numeric_architecture.as_str()),
    ] {
        let err = assert_every_loader_agrees(label, json).expect_err(label);
        assert!(
            matches!(err, Error::Json(_)),
            "{label}: expected Error::Json, got {err:?}"
        );
    }
}

#[test]
fn every_loader_returns_unsupported_architecture_for_an_unknown_one() {
    let json = MINIMAL_WAVENET.replace("\"WaveNet\"", "\"Transformer\"");

    let err = assert_every_loader_agrees("unknown_architecture", &json).unwrap_err();
    assert!(matches!(
        err,
        Error::UnsupportedArchitecture(architecture) if architecture == "Transformer"
    ));

    // Spelled out per loader as well, so a regression names the loader that broke.
    for (loader, err) in [
        (
            "from_slice",
            NamModel::from_slice(json.as_bytes()).unwrap_err(),
        ),
        (
            "from_reader",
            NamModel::from_reader(json.as_bytes()).unwrap_err(),
        ),
    ] {
        assert!(
            matches!(&err, Error::UnsupportedArchitecture(a) if a == "Transformer"),
            "{loader}: expected UnsupportedArchitecture, got {err:?}"
        );
    }
}

/// `MINIMAL_WAVENET` with a lone `0xFF` — never valid in UTF-8 — inside a string.
fn wavenet_with_invalid_utf8_in_a_string() -> Vec<u8> {
    let mut bytes = MINIMAL_WAVENET.as_bytes().to_vec();
    let at = MINIMAL_WAVENET.find("0.5.4").expect("version string");
    bytes[at] = 0xFF;
    bytes
}

#[test]
fn from_slice_rejects_invalid_utf8_as_a_json_error() {
    // Inside a string, where a lossy conversion would have let it through...
    let in_string = wavenet_with_invalid_utf8_in_a_string();
    assert!(std::str::from_utf8(&in_string).is_err());
    // ...and where no JSON token can start at all.
    let not_text: &[u8] = &[0xFF, 0xFE, 0x00, 0x7B];

    for (label, bytes) in [
        ("in a string", in_string.as_slice()),
        ("not text", not_text),
    ] {
        let err = NamModel::from_slice(bytes).unwrap_err();
        assert!(
            matches!(err, Error::Json(_)),
            "{label}: expected Error::Json, got {err:?}"
        );
    }
}

/// `MINIMAL_WAVENET` with an extra top-level key the parser ignores, whose string
/// value is a lone `0xFF`.
fn wavenet_with_invalid_utf8_in_an_ignored_field() -> Vec<u8> {
    let json = MINIMAL_WAVENET.replacen('{', r#"{ "not_a_nam_key": "X","#, 1);
    let at = json.find("\"X\"").expect("placeholder") + 1;
    let mut bytes = json.into_bytes();
    bytes[at] = 0xFF;
    bytes
}

#[test]
fn invalid_utf8_in_an_ignored_field_is_still_a_json_error() {
    // A typed parse skips the values of fields it does not know without checking
    // them, so this is the case a loader could let through. The same document with
    // a valid value loads, so it is the bad byte that is rejected.
    let valid = MINIMAL_WAVENET.replacen('{', r#"{ "not_a_nam_key": "X","#, 1);
    NamModel::from_slice(valid.as_bytes()).expect("an unknown key is ignored");

    let bytes = wavenet_with_invalid_utf8_in_an_ignored_field();
    assert!(std::str::from_utf8(&bytes).is_err());
    let err = NamModel::from_slice(&bytes).unwrap_err();
    assert!(
        matches!(err, Error::Json(_)),
        "expected Error::Json, got {err:?}"
    );
    assert_eq!(
        outcome(NamModel::from_reader(bytes.as_slice())),
        outcome(NamModel::from_slice(&bytes)),
    );
}

#[test]
fn from_reader_rejects_invalid_utf8_exactly_as_from_slice_does() {
    let bytes = wavenet_with_invalid_utf8_in_a_string();
    assert_eq!(
        outcome(NamModel::from_reader(bytes.as_slice())),
        outcome(NamModel::from_slice(&bytes)),
    );
}

/// Yields `prefix`, then fails every later `read` with `kind`.
struct FailsAfter<'a> {
    prefix: &'a [u8],
    kind: std::io::ErrorKind,
}

impl std::io::Read for FailsAfter<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.prefix.is_empty() {
            return Err(std::io::Error::new(self.kind, "link dropped"));
        }
        let n = self.prefix.len().min(buf.len());
        buf[..n].copy_from_slice(&self.prefix[..n]);
        self.prefix = &self.prefix[n..];
        Ok(n)
    }
}

#[test]
fn from_reader_reports_a_failing_reader_as_io_not_json() {
    // A transport failure is not a malformed file, even when it strikes mid-document
    // and even when what arrived so far is itself an unsupported architecture.
    let unknown = MINIMAL_WAVENET.replace("\"WaveNet\"", "\"Transformer\"");
    for (label, prefix) in [
        ("before any byte", &b""[..]),
        ("mid-document", &MINIMAL_WAVENET.as_bytes()[..40]),
        ("after a whole document", MINIMAL_WAVENET.as_bytes()),
        ("after an unknown architecture", unknown.as_bytes()),
    ] {
        let reader = FailsAfter {
            prefix,
            kind: std::io::ErrorKind::ConnectionReset,
        };
        match NamModel::from_reader(reader) {
            Err(Error::Io(err)) => {
                assert_eq!(err.kind(), std::io::ErrorKind::ConnectionReset, "{label}");
                assert_eq!(err.to_string(), "link dropped", "{label}");
            }
            other => panic!("{label}: expected Error::Io, got {other:?}"),
        }
    }
}

#[test]
fn from_file_reports_a_missing_file_as_io() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("no_such_model.nam");
    match NamModel::from_file(&path) {
        Err(Error::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        other => panic!("expected Error::Io, got {other:?}"),
    }
}

#[test]
fn from_file_still_reports_a_non_utf8_file_as_io() {
    // `from_file` has always read the file as text, so a file that is not UTF-8
    // fails the read (`Error::Io`) before any JSON is parsed. Pinned here because
    // the byte loaders differ: they report the same bytes as `Error::Json`.
    let path = scratch_file(
        "from_file_non_utf8.nam",
        &wavenet_with_invalid_utf8_in_a_string(),
    );
    match NamModel::from_file(&path) {
        Err(Error::Io(err)) => assert_eq!(err.kind(), std::io::ErrorKind::InvalidData),
        other => panic!("expected Error::Io, got {other:?}"),
    }
}

// --- File versions ---
//
// The loaders accept the versions NAM Core v0.6.0 accepts and refuse the ones it
// refuses, for the file and for every model nested in it. The verdicts in the tables
// below are NAM Core's own, not a reading of its source:
// `nam_core_gives_the_same_verdict_on_every_version` loads each one with the oracle.

fn fixture_json(name: &str) -> serde_json::Value {
    let text = std::fs::read_to_string(fixture_path(name)).expect("read fixture");
    serde_json::from_str(&text).expect("fixture is JSON")
}

/// `MINIMAL_WAVENET` declaring `version`.
fn minimal_wavenet_with_version(version: &str) -> serde_json::Value {
    let mut file: serde_json::Value = serde_json::from_str(MINIMAL_WAVENET).expect("JSON");
    file["version"] = version.into();
    file
}

/// Versions NAM Core loads.
const ACCEPTED_VERSIONS: &[&str] = &[
    "0.5.0", // the earliest supported
    "0.5.4",
    "0.5.99",
    "0.6.0",
    "0.6.7",
    "0.7.0", // the latest fully supported
    // A newer patch of the latest minor: NAM Core calls it partially supported,
    // warns on stderr and carries on.
    "0.7.1",
    "0.7.99",
    "0.7.2147483647",
    // NAM Core reads each component with `std::stoi`, so leading zeros pass.
    "0.05.4",
    "00.7.000",
];

/// Versions NAM Core refuses, the malformed ones included.
const REJECTED_VERSIONS: &[&str] = &[
    // Below the earliest.
    "0.4.0",
    "0.4.9",
    "0.0.0",
    // A newer minor.
    "0.8.0",
    "0.10.0",
    // A newer major, whatever its minor.
    "1.0.0",
    "1.5.0",
    "1.7.0",
    "2.0.0",
    // Not three dot-separated runs of ASCII digits.
    "",
    "banana",
    "0.5",
    "0.5.0.1",
    "0..4",
    "v0.5.4",
    "0.5.4-beta",
    "0.5.x",
    "+0.5.4",
    "0.-5.4",
    " 0.5.4",
    "0.5.4 ",
    "0.5.4\n",
    "０.５.４",
    // A component that does not fit a C++ `int`.
    "0.7.2147483648",
    "0.5.99999999999999999999",
];

fn assert_unsupported_version(result: Result<NamModel, Error>, version: &str, what: &str) {
    match result {
        Err(Error::UnsupportedVersion(found)) => assert_eq!(found, version, "{what}"),
        other => panic!("{what}: expected UnsupportedVersion({version:?}), got {other:?}"),
    }
}

#[test]
fn every_loader_accepts_the_versions_nam_core_loads() {
    for (i, version) in ACCEPTED_VERSIONS.iter().enumerate() {
        let json = minimal_wavenet_with_version(version).to_string();
        let model = assert_every_loader_agrees(&format!("accepted_version_{i}"), &json)
            .unwrap_or_else(|err| panic!("version {version:?} must load, got {err:?}"));
        // Kept as written, leading zeros and all.
        assert_eq!(model.version, *version);
    }
}

#[test]
fn every_loader_refuses_the_versions_nam_core_refuses() {
    for (i, version) in REJECTED_VERSIONS.iter().enumerate() {
        let json = minimal_wavenet_with_version(version).to_string();
        let result = assert_every_loader_agrees(&format!("rejected_version_{i}"), &json);
        assert_unsupported_version(result, version, "file version");
    }
}

#[test]
fn an_unsupported_version_is_reported_before_the_config_is_read() {
    // The point of the check: a file too old to have the shape the parser expects
    // says that it is too old, not that a field is missing.
    let mut alien_config = minimal_wavenet_with_version("0.4.0");
    alien_config["config"] = serde_json::json!({ "layer_stack": "from another era" });

    let mut config_not_an_object = minimal_wavenet_with_version("0.4.0");
    config_not_an_object["config"] = serde_json::json!("see weights");

    let mut no_weights = minimal_wavenet_with_version("0.4.0");
    no_weights.as_object_mut().unwrap().remove("weights");

    // NAM Core checks the version before it looks the architecture up, too.
    let mut unknown_architecture = minimal_wavenet_with_version("0.4.0");
    unknown_architecture["architecture"] = "Transformer".into();

    for (label, file) in [
        ("alien_config", alien_config),
        ("config_not_an_object", config_not_an_object),
        ("no_weights", no_weights),
        ("unknown_architecture", unknown_architecture),
    ] {
        // Each of these is a parse error or an unknown architecture at a version
        // that is supported...
        let mut supported = file.clone();
        supported["version"] = "0.5.4".into();
        let err = NamModel::from_json_str(&supported.to_string()).expect_err(label);
        assert!(
            matches!(err, Error::Json(_) | Error::UnsupportedArchitecture(_)),
            "{label}: {err:?}"
        );

        // ...and a version error at one that is not.
        let result = assert_every_loader_agrees(&format!("old_version_{label}"), &file.to_string());
        assert_unsupported_version(result, "0.4.0", label);
    }
}

#[test]
fn a_version_that_is_not_a_string_is_still_a_json_error() {
    // There is no version to name, so the typed parse reports the field.
    for (label, version) in [
        ("number", serde_json::json!(0.5)),
        ("null", serde_json::Value::Null),
        ("array", serde_json::json!([0, 5, 4])),
    ] {
        let mut file = minimal_wavenet_with_version("0.5.4");
        file["version"] = version;
        let err =
            assert_every_loader_agrees(&format!("version_not_a_string_{label}"), &file.to_string())
                .expect_err(label);
        assert!(matches!(err, Error::Json(_)), "{label}: {err:?}");
    }
}

/// Versions for a nested model. NAM Core builds each one with the loader it uses
/// for a whole file, so the same rule applies.
const NESTED_ACCEPTED: &[&str] = &["0.5.0", "0.7.0", "0.7.1"];
const NESTED_REJECTED: &[&str] = &["0.4.0", "0.8.0", "1.0.0", "banana"];

/// `condition_dsp_mono.nam` with its `condition_dsp` declaring `version`.
fn with_condition_dsp_version(version: &str) -> serde_json::Value {
    let mut file = fixture_json("condition_dsp_mono.nam");
    file["config"]["condition_dsp"]["version"] = version.into();
    file
}

/// `slimmable_container.nam` with its second submodel declaring `version`.
fn with_submodel_version(version: &str) -> serde_json::Value {
    let mut file = fixture_json("slimmable_container.nam");
    file["config"]["submodels"][1]["model"]["version"] = version.into();
    file
}

/// A model nested two deep: `slimmable_container.nam` with its last submodel
/// replaced by a WaveNet whose `condition_dsp` declares `version`.
fn with_submodel_condition_dsp_version(version: &str) -> serde_json::Value {
    let mut file = fixture_json("slimmable_container.nam");
    let submodels = file["config"]["submodels"].as_array_mut().unwrap();
    submodels.last_mut().unwrap()["model"] = with_condition_dsp_version(version);
    file
}

/// `sequential_wavenet_linear.nam` with its second child declaring `version`.
fn with_sequential_child_version(version: &str) -> serde_json::Value {
    let mut file = fixture_json("sequential_wavenet_linear.nam");
    file["config"]["models"][1]["version"] = version.into();
    file
}

/// A child two deep: `sequential_nested.nam`, whose second child is a Sequential,
/// with that one's second child declaring `version`.
fn with_sequential_grandchild_version(version: &str) -> serde_json::Value {
    let mut file = fixture_json("sequential_nested.nam");
    file["config"]["models"][1]["config"]["models"][1]["version"] = version.into();
    file
}

/// And through the other kind of nesting: `sequential_nested.nam`, whose first
/// child is a container, with that one's first submodel declaring `version`.
fn with_sequential_container_submodel_version(version: &str) -> serde_json::Value {
    let mut file = fixture_json("sequential_nested.nam");
    file["config"]["models"][0]["config"]["submodels"][0]["model"]["version"] = version.into();
    file
}

#[test]
fn a_sequential_child_is_held_to_the_same_versions() {
    type Craft = fn(&str) -> serde_json::Value;
    let places: [(&str, Craft); 3] = [
        ("child", with_sequential_child_version),
        ("grandchild", with_sequential_grandchild_version),
        (
            "container_submodel",
            with_sequential_container_submodel_version,
        ),
    ];
    for (place, craft) in places {
        for version in NESTED_ACCEPTED {
            let json = craft(version).to_string();
            let model = NamModel::from_json_str(&json)
                .unwrap_or_else(|err| panic!("{place} {version:?} must load, got {err:?}"));
            Model::from_nam(&model).expect("and build");
        }
        for (i, version) in NESTED_REJECTED.iter().enumerate() {
            let json = craft(version).to_string();
            let result = assert_every_loader_agrees(&format!("sequential_{place}_{i}"), &json);
            assert_unsupported_version(result, version, place);
        }
    }
}

#[test]
fn a_condition_dsp_is_held_to_the_same_versions() {
    for version in NESTED_ACCEPTED {
        let json = with_condition_dsp_version(version).to_string();
        let model = NamModel::from_json_str(&json)
            .unwrap_or_else(|err| panic!("condition_dsp {version:?} must load, got {err:?}"));
        Model::from_nam(&model).expect("and build");
    }
    for (i, version) in NESTED_REJECTED.iter().enumerate() {
        let json = with_condition_dsp_version(version).to_string();
        let result = assert_every_loader_agrees(&format!("condition_dsp_version_{i}"), &json);
        assert_unsupported_version(result, version, "condition_dsp version");
    }
}

#[test]
fn a_submodel_is_held_to_the_same_versions() {
    for version in NESTED_ACCEPTED {
        let json = with_submodel_version(version).to_string();
        let model = NamModel::from_json_str(&json)
            .unwrap_or_else(|err| panic!("submodel {version:?} must load, got {err:?}"));
        Model::from_nam(&model).expect("and build");
    }
    for (i, version) in NESTED_REJECTED.iter().enumerate() {
        let json = with_submodel_version(version).to_string();
        let result = assert_every_loader_agrees(&format!("submodel_version_{i}"), &json);
        assert_unsupported_version(result, version, "submodel version");
    }
}

#[test]
fn a_model_nested_two_deep_is_held_to_the_same_versions() {
    for version in NESTED_ACCEPTED {
        let json = with_submodel_condition_dsp_version(version).to_string();
        let model = NamModel::from_json_str(&json)
            .unwrap_or_else(|err| panic!("{version:?} two deep must load, got {err:?}"));
        Model::from_nam(&model).expect("and build");
    }
    for version in NESTED_REJECTED {
        let json = with_submodel_condition_dsp_version(version).to_string();
        assert_unsupported_version(NamModel::from_json_str(&json), version, "two deep");
    }
}

/// Whether the NAM Core oracle loads `file`, or `None` when the oracle is not built.
/// When it refuses, it has to be the version it refuses.
fn nam_core_loads(label: &str, file: &serde_json::Value) -> Option<bool> {
    let oracle = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/build/oracle");
    if !oracle.exists() {
        return None;
    }
    let path = scratch_file(
        &format!("nam_core_version_{label}.nam"),
        file.to_string().as_bytes(),
    );
    let output = std::process::Command::new(&oracle)
        .arg("--prewarm-samples")
        .arg(&path)
        .output()
        .expect("run the oracle");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            // The second is a component too large for an `int`, which NAM Core
            // refuses by another route.
            stderr.contains("unsupported version")
                || stderr.contains("Version string out of range"),
            "{label}: NAM Core refused the file for another reason: {stderr}"
        );
    }
    Some(output.status.success())
}

/// The tables above against the live NAM Core oracle, so they are its verdicts and
/// not a reading of its source: every version, as the file's own and nested, goes
/// through NAM Core and through nam-rs in the same file. Run it after moving the
/// NAM Core submodule; that is what tells you its supported range has moved. Skips
/// when the oracle binary is not built, as in CI.
#[test]
fn nam_core_gives_the_same_verdict_on_every_version() {
    type Craft = fn(&str) -> serde_json::Value;
    // A whole model that NAM Core can build, where `MINIMAL_WAVENET` only parses.
    let with_file_version: Craft = |version| {
        let mut file = fixture_json("reference.nam");
        file["version"] = version.into();
        file
    };
    let tables: [(&str, Craft, &[&str], &[&str]); 7] = [
        (
            "file",
            with_file_version,
            ACCEPTED_VERSIONS,
            REJECTED_VERSIONS,
        ),
        (
            "condition_dsp",
            with_condition_dsp_version,
            NESTED_ACCEPTED,
            NESTED_REJECTED,
        ),
        (
            "submodel",
            with_submodel_version,
            NESTED_ACCEPTED,
            NESTED_REJECTED,
        ),
        (
            "two_deep",
            with_submodel_condition_dsp_version,
            NESTED_ACCEPTED,
            NESTED_REJECTED,
        ),
        (
            "sequential_child",
            with_sequential_child_version,
            NESTED_ACCEPTED,
            NESTED_REJECTED,
        ),
        (
            "sequential_grandchild",
            with_sequential_grandchild_version,
            NESTED_ACCEPTED,
            NESTED_REJECTED,
        ),
        (
            "sequential_container_submodel",
            with_sequential_container_submodel_version,
            NESTED_ACCEPTED,
            NESTED_REJECTED,
        ),
    ];

    let mut checked = 0;
    for (place, craft, accepted, rejected) in tables {
        let verdicts = accepted
            .iter()
            .map(|version| (version, true))
            .chain(rejected.iter().map(|version| (version, false)));
        for (i, (version, expect_loads)) in verdicts.enumerate() {
            let file = craft(version);
            let Some(loads) = nam_core_loads(&format!("{place}_{i}"), &file) else {
                eprintln!("skip: oracle binary not built");
                return;
            };
            assert_eq!(
                loads, expect_loads,
                "NAM Core on {place} version {version:?}"
            );

            let ours = NamModel::from_json_str(&file.to_string());
            if loads {
                ours.unwrap_or_else(|err| panic!("{place} version {version:?}: {err:?}"));
            } else {
                assert_unsupported_version(ours, version, place);
            }
            checked += 1;
        }
    }
    eprintln!("NAM Core agreed on {checked} version verdicts");
}

#[test]
fn the_first_unsupported_version_in_file_order_is_the_one_named() {
    // The file's own version comes before those nested in it...
    let mut file = fixture_json("condition_dsp_mono.nam");
    file["version"] = "0.3.0".into();
    file["config"]["condition_dsp"]["version"] = "0.9.0".into();
    assert_unsupported_version(
        NamModel::from_json_str(&file.to_string()),
        "0.3.0",
        "file before condition_dsp",
    );

    // ...and an earlier submodel before a later one. NAM Core names the same two.
    let mut file = fixture_json("slimmable_container.nam");
    file["config"]["submodels"][0]["model"]["version"] = "0.3.0".into();
    file["config"]["submodels"][1]["model"]["version"] = "0.9.0".into();
    assert_unsupported_version(
        NamModel::from_json_str(&file.to_string()),
        "0.3.0",
        "first submodel before second",
    );

    // The same for a Sequential: its own version, then its children's in order,
    // each child's nested models before the next child.
    let mut file = fixture_json("sequential_nested.nam");
    file["config"]["models"][0]["config"]["submodels"][1]["model"]["version"] = "0.3.0".into();
    file["config"]["models"][1]["version"] = "0.9.0".into();
    assert_unsupported_version(
        NamModel::from_json_str(&file.to_string()),
        "0.3.0",
        "inside the first child before the second child",
    );
    file["version"] = "0.2.0".into();
    assert_unsupported_version(
        NamModel::from_json_str(&file.to_string()),
        "0.2.0",
        "the Sequential before its children",
    );
}

#[test]
fn a_nested_model_that_is_never_read_is_not_version_checked() {
    // Only a WaveNet has a `condition_dsp`. NAM Core never looks at the key in an
    // LSTM's config and loads this file, so its version cannot be what refuses it.
    let mut file = fixture_json("reference_lstm.nam");
    file["config"]["condition_dsp"] = minimal_wavenet_with_version("0.4.0");
    NamModel::from_json_str(&file.to_string()).expect("stray condition_dsp is ignored");

    // Likewise `models`, which only a Sequential reads.
    let mut file = fixture_json("reference_lstm.nam");
    file["config"]["models"] = serde_json::json!([minimal_wavenet_with_version("0.4.0")]);
    NamModel::from_json_str(&file.to_string()).expect("stray models is ignored");
}

#[test]
fn deserializing_a_nam_model_directly_refuses_an_unsupported_version_too() {
    // `NamModel` implements `Deserialize`, so a caller can skip the loaders. That
    // route has only `serde_json::Error` to fail with, but it must still fail.
    let err = serde_json::from_value::<NamModel>(minimal_wavenet_with_version("0.4.0"))
        .expect_err("0.4.0 must not deserialize");
    assert!(err.to_string().contains("\"0.4.0\""), "{err}");

    let mut nested = fixture_json("condition_dsp_mono.nam");
    nested["config"]["condition_dsp"]["version"] = "0.8.0".into();
    let err = serde_json::from_value::<NamModel>(nested).expect_err("nested 0.8.0");
    assert!(err.to_string().contains("\"0.8.0\""), "{err}");

    let err = serde_json::from_value::<NamModel>(with_sequential_child_version("0.8.0"))
        .expect_err("Sequential child 0.8.0");
    assert!(err.to_string().contains("\"0.8.0\""), "{err}");

    serde_json::from_value::<NamModel>(minimal_wavenet_with_version("0.7.1"))
        .expect("0.7.1 deserializes");
}

#[test]
fn the_unsupported_version_message_names_the_version_and_the_supported_range() {
    let err =
        NamModel::from_json_str(&minimal_wavenet_with_version("0.4.2").to_string()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "unsupported .nam file version \"0.4.2\": supported versions are 0.5.0 up to 0.7.x"
    );
}
