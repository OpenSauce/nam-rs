//! Where a layer array's `secondary_activation` is read, and where it is not.
//!
//! The key names the activation of a gate. NAM Core (`NAM/wavenet/model.cpp`, v0.6.0)
//! reads it only for a layer that `gating_mode` makes GATED or BLENDED. For a layer
//! with no gate it never looks at the key, so whatever the file holds there loads and
//! changes nothing. It never looks at it for a file that uses the older `gated` key
//! either: there a gate is always a Sigmoid.
//!
//! The table below is NAM Core's behaviour, measured on the oracle, for every form of
//! gating against every kind of value. `the_table_holds` holds nam-rs to it using
//! the committed oracle outputs of the two files the cases are made from.
//! `nam_core_agrees_with_the_table` puts every case through the live oracle, so that
//! the table is NAM Core's verdicts and not a reading of its source; it skips when
//! the oracle binary is not built, as in CI.

use std::path::{Path, PathBuf};

use nam_rs::{Error, Model, NamModel};
use serde_json::{json, Value};

mod common;

/// How a file says whether its layers are gated.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    /// `"gating_mode": ["none", "none"]`
    NoneList,
    /// `"gating_mode": "none"`
    NoneScalar,
    /// Neither `gating_mode` nor `gated`.
    NoGatingKey,
    /// The older key: `"gated": false`.
    LegacyUngated,
    /// `"gating_mode": ["gated", "gated"]`
    GatedList,
    /// `"gating_mode": "gated"`
    GatedScalar,
    /// The older key: `"gated": true`.
    LegacyGated,
}

const FORMS: [Form; 7] = [
    Form::NoneList,
    Form::NoneScalar,
    Form::NoGatingKey,
    Form::LegacyUngated,
    Form::GatedList,
    Form::GatedScalar,
    Form::LegacyGated,
];

/// What a file does.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    /// Loads and gives the output of the file the case was made from: the key was
    /// not read (and a gate, if there is one, is the default Sigmoid), or it was read
    /// and says Sigmoid.
    Base,
    /// Loads, with the gate activation the key names: the output is not the base
    /// file's.
    Used,
    /// Does not load.
    Refused,
    /// NAM Core loads it and uses the activation. nam-rs refuses it by name, because
    /// the activation is one it does not implement (PReLU, issue #39).
    NotImplemented,
}

use Verdict::{Base as B, NotImplemented as N, Refused as R, Used as U};

/// `(what, the value of secondary_activation as JSON or None for no key, verdicts)`,
/// the verdicts in the order of [`FORMS`]: the four ungated forms, then a list of
/// gated, a single "gated", and the older `"gated": true`. Both files have two layers.
#[rustfmt::skip]
const TABLE: &[(&str, Option<&str>, [Verdict; 7])] = &[
    //                                                       ungated      gated
    //                                                       list scalar none legacy | list scalar legacy
    ("no key",              None,                           [B, B, B, B,  B, B, B]),
    ("null",                Some("null"),                   [B, B, B, B,  R, R, B]),
    ("an empty name",       Some(r#""""#),                  [B, B, B, B,  R, R, B]),
    ("an unknown name",     Some(r#""NotAnActivation""#),   [B, B, B, B,  R, R, B]),
    ("a number",            Some("5"),                      [B, B, B, B,  R, R, B]),
    ("Sigmoid",             Some(r#""Sigmoid""#),           [B, B, B, B,  B, B, B]),
    ("Sigmoid as a dict",   Some(r#"{"type": "Sigmoid"}"#), [B, B, B, B,  B, B, B]),
    ("Tanh",                Some(r#""Tanh""#),              [B, B, B, B,  U, U, B]),
    ("PReLU",               Some(r#"{"type": "PReLU", "negative_slopes": [0.1]}"#),
                                                            [B, B, B, B,  N, N, B]),
    ("a list of nulls",     Some("[null, null]"),           [B, B, B, B,  R, R, B]),
    ("a list of empty names", Some(r#"["", ""]"#),          [B, B, B, B,  R, R, B]),
    ("a list of Tanh",      Some(r#"["Tanh", "Tanh"]"#),    [B, B, B, B,  U, R, B]),
    // A list is checked against the number of layers only when `gating_mode` is a
    // list too, and then whether or not any layer is gated.
    ("a list one short",    Some(r#"["Sigmoid"]"#),         [R, B, B, B,  R, R, B]),
    ("a list one long",     Some(r#"["Sigmoid", "Sigmoid", "Sigmoid"]"#),
                                                            [R, B, B, B,  R, R, B]),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn load_json(name: &str) -> Value {
    let raw = std::fs::read_to_string(fixture(name))
        .unwrap_or_else(|e| panic!("missing fixture {name}: {e}"));
    serde_json::from_str(&raw).expect("fixture must be JSON")
}

fn load_samples(name: &str) -> Vec<f32> {
    serde_json::from_value(load_json(name)).expect("fixture must be a JSON array of numbers")
}

/// The committed model, input and NAM Core output a form's cases are made from:
/// `a2_grouped.nam` has no gate, and `a2_gated.nam` gates both layers with a Sigmoid.
fn base(form: Form) -> (&'static str, &'static str, &'static str) {
    match form {
        Form::NoneList | Form::NoneScalar | Form::NoGatingKey | Form::LegacyUngated => (
            "a2_grouped.nam",
            "input_a2_grouped.json",
            "expected_a2_grouped.json",
        ),
        Form::GatedList | Form::GatedScalar | Form::LegacyGated => (
            "a2_gated.nam",
            "input_a2_gated.json",
            "expected_a2_gated.json",
        ),
    }
}

/// The base file with its gating written in `form` and `secondary_activation` set to
/// `value`, or removed for `None`.
fn case(form: Form, value: Option<&str>) -> Value {
    let mut file = load_json(base(form).0);
    let layer = file["config"]["layers"][0]
        .as_object_mut()
        .expect("a layer array");
    assert_eq!(layer["dilations"].as_array().map(Vec::len), Some(2));
    layer.remove("gating_mode");
    layer.remove("gated");
    layer.remove("secondary_activation");
    match form {
        Form::NoneList => layer.insert("gating_mode".into(), json!(["none", "none"])),
        Form::NoneScalar => layer.insert("gating_mode".into(), json!("none")),
        Form::NoGatingKey => None,
        Form::LegacyUngated => layer.insert("gated".into(), json!(false)),
        Form::GatedList => layer.insert("gating_mode".into(), json!(["gated", "gated"])),
        Form::GatedScalar => layer.insert("gating_mode".into(), json!("gated")),
        Form::LegacyGated => layer.insert("gated".into(), json!(true)),
    };
    if let Some(value) = value {
        let value: Value = serde_json::from_str(value).expect("the table's JSON");
        layer.insert("secondary_activation".into(), value);
    }
    file
}

/// Every cell of the table: `(description, form, file, verdict)`.
fn cases() -> Vec<(String, Form, Value, Verdict)> {
    let mut cases = Vec::new();
    for &(what, value, verdicts) in TABLE {
        for (form, verdict) in FORMS.into_iter().zip(verdicts) {
            cases.push((
                format!("{what}, {form:?}"),
                form,
                case(form, value),
                verdict,
            ));
        }
    }
    cases
}

/// Load `file` and run `input` through it, or say why it does not load.
fn run(file: &Value, input: &[f32]) -> Result<Vec<f32>, Error> {
    let nam = NamModel::from_json_str(&file.to_string())?;
    let mut model = Model::from_nam(&nam)?;
    let mut out = input.to_vec();
    model.process_buffer(&mut out);
    Ok(out)
}

#[test]
fn the_table_holds() {
    // Every case runs before anything is asserted, so one failure does not hide the
    // others.
    let mut failures = Vec::new();
    for (what, form, file, verdict) in cases() {
        let (_, input, expected) = base(form);
        let (input, want) = (load_samples(input), load_samples(expected));
        let got = run(&file, &input);
        let problem = match (verdict, &got) {
            (Verdict::Base, Ok(out)) => {
                let diff = common::diff(out, &want);
                (!diff.within_bounds()).then(|| format!("is not the base output: {diff}"))
            }
            (Verdict::Used, Ok(out)) => {
                let diff = common::diff(out, &want);
                diff.within_bounds()
                    .then(|| format!("is the base output, so the key was not used: {diff}"))
            }
            (Verdict::Refused, Err(_)) => None,
            (Verdict::NotImplemented, Err(Error::UnsupportedActivation(name))) => {
                (name != "PReLU").then(|| format!("refused for {name:?}, not for PReLU"))
            }
            (_, Ok(_)) => Some("loaded".to_string()),
            (_, Err(e)) => Some(format!("was refused: {e}")),
        };
        if let Some(problem) = problem {
            failures.push(format!("{what} (expected {verdict:?}): {problem}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of the cases:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The output of the NAM Core oracle for `file` on `input`, `Err` with what it
/// printed when it refuses the file, or `None` when the oracle is not built.
fn nam_core(label: usize, file: &Value, input: &[f32]) -> Option<Result<Vec<f32>, String>> {
    let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/build/oracle");
    if !oracle.exists() {
        return None;
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let model_path = dir.join(format!("secondary_activation_{label}.nam"));
    let in_path = dir.join(format!("secondary_activation_{label}_in.json"));
    let out_path = dir.join(format!("secondary_activation_{label}_out.json"));
    std::fs::write(&model_path, file.to_string()).expect("write scratch model");
    std::fs::write(&in_path, json!(input).to_string()).expect("write scratch input");
    let output = std::process::Command::new(&oracle)
        .args([&model_path, &in_path, &out_path])
        .output()
        .expect("run the oracle");
    let result = if output.status.success() {
        let raw = std::fs::read_to_string(&out_path).expect("read the oracle's output");
        Ok(serde_json::from_str(&raw).expect("the oracle writes a JSON array"))
    } else {
        Err(String::from_utf8_lossy(&output.stderr).into_owned())
    };
    for path in [&model_path, &in_path, &out_path] {
        let _ = std::fs::remove_file(path);
    }
    Some(result)
}

/// The table against the live NAM Core oracle. Where the table says a case gives the
/// base output, NAM Core's output for it has to equal the committed one value for
/// value. Where it says the key is used, NAM Core's output has to differ, and nam-rs
/// is held to the parity bounds against that output. Run it after moving the NAM
/// Core submodule. Skips when the oracle binary is not built, as in CI.
#[test]
fn nam_core_agrees_with_the_table() {
    let mut failures = Vec::new();
    let cases = cases();
    for (i, (what, form, file, verdict)) in cases.iter().enumerate() {
        let (_, input, expected) = base(*form);
        let (input, want) = (load_samples(input), load_samples(expected));
        let Some(core) = nam_core(i, file, &input) else {
            eprintln!("skip: oracle binary not built");
            return;
        };
        let problem = match (verdict, &core) {
            (Verdict::Base, Ok(out)) => (out != &want).then(|| "is not the base output".into()),
            (Verdict::Used | Verdict::NotImplemented, Ok(out)) if out == &want => {
                Some("is the base output, so NAM Core did not use the key".to_string())
            }
            (Verdict::Used, Ok(out)) => match run(file, &input) {
                Ok(ours) => {
                    let diff = common::diff(&ours, out);
                    (!diff.within_bounds()).then(|| format!("nam-rs against NAM Core: {diff}"))
                }
                Err(e) => Some(format!("nam-rs refuses it: {e}")),
            },
            (Verdict::NotImplemented, Ok(_)) => None,
            (Verdict::Refused, Err(_)) => None,
            (_, Ok(_)) => Some("NAM Core loaded it".to_string()),
            (_, Err(why)) => Some(format!("NAM Core refused it: {}", why.trim())),
        };
        if let Some(problem) = problem {
            failures.push(format!("{what} (expected {verdict:?}): {problem}"));
        }
    }
    assert!(
        failures.is_empty(),
        "NAM Core disagrees on {} of {} cases:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    eprintln!("NAM Core agreed on {} cases", cases.len());
}
