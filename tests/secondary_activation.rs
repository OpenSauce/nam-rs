//! Where a layer array's `secondary_activation` is read, and where it is not.
//!
//! The key names the activation of a gate. NAM Core (`NAM/wavenet/model.cpp`, v0.6.0)
//! reads it only for a layer that `gating_mode` makes GATED or BLENDED. For a layer
//! with no gate it never looks at the key, so whatever the file holds there loads and
//! changes nothing. It never looks at it for a file that uses the older `gated` key
//! either: there a gate is always a Sigmoid.
//!
//! The table below is NAM Core's behaviour, measured on the oracle, for every form of
//! gating against every kind of value. Each case is one of three committed files with
//! its gating keys rewritten, and a case that loads is held to a committed NAM Core
//! output for that file with the gate the table says it runs
//! (`tests/fixtures/make_gate_activation_fixtures.py`). `the_table_holds` holds
//! nam-rs to the table. `nam_core_agrees_with_the_table` puts every case through the
//! live oracle, so that the table is NAM Core's verdicts and not a reading of its
//! source; it skips when the oracle binary is not built, as in CI.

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
    /// `"gating_mode": ["blended", "blended"]`
    BlendedList,
    /// `"gating_mode": "blended"`
    BlendedScalar,
}

const FORMS: [Form; 9] = [
    Form::NoneList,
    Form::NoneScalar,
    Form::NoGatingKey,
    Form::LegacyUngated,
    Form::GatedList,
    Form::GatedScalar,
    Form::LegacyGated,
    Form::BlendedList,
    Form::BlendedScalar,
];

/// The file a form's cases are made from. All three have one layer array of two
/// layers.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Base {
    /// `a2_grouped.nam`: no gate.
    Ungated,
    /// `a2_gated.nam`
    Gated,
    /// `a2_blended.nam`
    Blended,
}

impl Form {
    fn base(self) -> Base {
        match self {
            Form::NoneList | Form::NoneScalar | Form::NoGatingKey | Form::LegacyUngated => {
                Base::Ungated
            }
            Form::GatedList | Form::GatedScalar | Form::LegacyGated => Base::Gated,
            Form::BlendedList | Form::BlendedScalar => Base::Blended,
        }
    }
}

impl Base {
    fn stem(self) -> &'static str {
        match self {
            Base::Ungated => "grouped",
            Base::Gated => "gated",
            Base::Blended => "blended",
        }
    }

    fn input(self) -> Vec<f32> {
        load_samples(&format!("input_a2_{}.json", self.stem()))
    }
}

/// What a file does.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    /// Loads, and every gate is a Sigmoid: the key was not read, or it was read and
    /// says Sigmoid. For a file with no gate this is that file's output.
    Default,
    /// Loads, and every gate is a Tanh, as the key says.
    Tanh,
    /// Loads, with a Tanh gate on the first layer and a Sigmoid on the second, as
    /// the key's list says.
    TanhSigmoid,
    /// Does not load.
    Refused,
    /// NAM Core loads it and runs the activation as the gate. nam-rs refuses it by
    /// name, because the activation is one it does not implement: PReLU or
    /// LeakyHardtanh (issue #39).
    NotImplemented,
}

use Verdict::{Default as D, NotImplemented as N, Refused as R, Tanh as T, TanhSigmoid as M};

/// `(what, the value of secondary_activation as JSON or None for no key, verdicts)`,
/// the verdicts in the order of [`FORMS`].
#[rustfmt::skip]
const TABLE: &[(&str, Option<&str>, [Verdict; 9])] = &[
    //                                   no gate                    | GATED               | BLENDED
    //                                   list scalar no-key legacy  | list scalar legacy  | list scalar
    ("no key",           None,                            [D, D, D, D,  D, D, D,  D, D]),
    ("null",             Some("null"),                    [D, D, D, D,  R, R, D,  R, R]),
    ("an empty name",    Some(r#""""#),                   [D, D, D, D,  R, R, D,  R, R]),
    ("an unknown name",  Some(r#""NotAnActivation""#),    [D, D, D, D,  R, R, D,  R, R]),
    ("a number",         Some("5"),                       [D, D, D, D,  R, R, D,  R, R]),
    ("Sigmoid",          Some(r#""Sigmoid""#),            [D, D, D, D,  D, D, D,  D, D]),
    ("Sigmoid, a dict",  Some(r#"{"type": "Sigmoid"}"#),  [D, D, D, D,  D, D, D,  D, D]),
    ("Tanh",             Some(r#""Tanh""#),               [D, D, D, D,  T, T, D,  T, T]),
    ("Tanh, a dict",     Some(r#"{"type": "Tanh"}"#),     [D, D, D, D,  T, T, D,  T, T]),
    ("PReLU",            Some(r#"{"type": "PReLU", "negative_slopes": [0.1]}"#),
                                                          [D, D, D, D,  N, N, D,  N, N]),
    ("LeakyHardtanh",    Some(r#""LeakyHardtanh""#),      [D, D, D, D,  N, N, D,  N, N]),
    // A list gives each layer its own gate when `gating_mode` is a list too. Under a
    // single `gating_mode` NAM Core wants one activation and refuses a list.
    ("a list of nulls",  Some("[null, null]"),            [D, D, D, D,  R, R, D,  R, R]),
    ("a list of empty names", Some(r#"["", ""]"#),        [D, D, D, D,  R, R, D,  R, R]),
    ("a list of Tanh",   Some(r#"["Tanh", "Tanh"]"#),     [D, D, D, D,  T, R, D,  T, R]),
    ("Tanh then Sigmoid", Some(r#"["Tanh", "Sigmoid"]"#), [D, D, D, D,  M, R, D,  M, R]),
    // A list is held to the number of layers only when `gating_mode` is a list too,
    // and then whether or not any layer is gated.
    ("a list one short", Some(r#"["Sigmoid"]"#),          [R, D, D, D,  R, R, D,  R, R]),
    ("a list one long",  Some(r#"["Sigmoid", "Sigmoid", "Sigmoid"]"#),
                                                          [R, D, D, D,  R, R, D,  R, R]),
];

/// The committed NAM Core output for `base` run with the gates `verdict` names, or
/// `None` for a verdict that is not a loaded model. A file with no gate has the one
/// output.
fn reference(base: Base, verdict: Verdict) -> Option<&'static str> {
    Some(match (base, verdict) {
        (_, Verdict::Refused | Verdict::NotImplemented) => return None,
        (Base::Ungated, Verdict::Default) => "expected_a2_grouped.json",
        (Base::Ungated, _) => panic!("a file with no gate cannot run {verdict:?}"),
        // `a2_gated.nam` as committed gates with Sigmoid.
        (Base::Gated, Verdict::Default) => "expected_a2_gated.json",
        (Base::Gated, Verdict::Tanh) => "expected_a2_gated_gate_tanh.json",
        (Base::Gated, Verdict::TanhSigmoid) => "expected_a2_gated_gate_tanh_sigmoid.json",
        // `a2_blended.nam` as committed gates with Tanh.
        (Base::Blended, Verdict::Default) => "expected_a2_blended_gate_sigmoid.json",
        (Base::Blended, Verdict::Tanh) => "expected_a2_blended.json",
        (Base::Blended, Verdict::TanhSigmoid) => "expected_a2_blended_gate_tanh_sigmoid.json",
    })
}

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

/// The form's base file with its gating written in `form` and `secondary_activation`
/// set to `value`, or removed for `None`.
fn case(form: Form, value: Option<&str>) -> Value {
    let mut file = load_json(&format!("a2_{}.nam", form.base().stem()));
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
        Form::BlendedList => layer.insert("gating_mode".into(), json!(["blended", "blended"])),
        Form::BlendedScalar => layer.insert("gating_mode".into(), json!("blended")),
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

/// A case that loads is told from another gate by its output, so the committed
/// outputs for one file have to be further apart than the parity bounds reach.
/// Otherwise `the_table_holds` would pass whichever gate ran.
#[test]
fn the_references_tell_the_gates_apart() {
    for base in [Base::Gated, Base::Blended] {
        let gates = [Verdict::Default, Verdict::Tanh, Verdict::TanhSigmoid];
        for (i, &a) in gates.iter().enumerate() {
            for &b in &gates[i + 1..] {
                let (file_a, file_b) = (reference(base, a).unwrap(), reference(base, b).unwrap());
                let diff = common::diff(&load_samples(file_a), &load_samples(file_b));
                eprintln!("{file_a} against {file_b}: {diff}");
                // A hundred times the bound, so that an output inside the bounds of
                // one reference is far outside those of another.
                assert!(
                    diff.esr > 100.0 * common::MAX_ESR,
                    "{file_a} and {file_b} are too close to tell apart: {diff}"
                );
            }
        }
    }
}

#[test]
fn the_table_holds() {
    // Every case runs before anything is asserted, so one failure does not hide the
    // others.
    let mut failures = Vec::new();
    for (what, form, file, verdict) in cases() {
        let base = form.base();
        let got = run(&file, &base.input());
        let problem = match (reference(base, verdict), verdict, &got) {
            (Some(expected), _, Ok(out)) => {
                let diff = common::diff(out, &load_samples(expected));
                (!diff.within_bounds()).then(|| format!("is not {expected}: {diff}"))
            }
            // Refused for the value itself, not for something else about the file.
            (None, Verdict::Refused, Err(Error::UnsupportedActivation(_)))
            | (None, Verdict::Refused, Err(Error::UnsupportedFeature(_)))
            | (None, Verdict::Refused, Err(Error::Json(_))) => None,
            (None, Verdict::NotImplemented, Err(Error::UnsupportedActivation(name))) => {
                (!["PReLU", "LeakyHardtanh"].contains(&name.as_str()))
                    .then(|| format!("refused for {name:?}"))
            }
            (_, _, Ok(_)) => Some("loaded".to_string()),
            (_, _, Err(e)) => Some(format!("was refused: {e}")),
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

/// A refusal says which key it is about: a `null` on a gated layer is a fault in
/// `secondary_activation`, not in `activation`.
#[test]
fn a_refused_gate_activation_names_its_key() {
    for form in [Form::GatedList, Form::GatedScalar, Form::BlendedScalar] {
        let nam = NamModel::from_json_str(&case(form, Some("null")).to_string()).expect("parses");
        match Model::from_nam(&nam) {
            Err(Error::UnsupportedFeature(why)) => {
                assert!(why.starts_with("secondary_activation"), "{form:?}: {why}")
            }
            other => panic!(
                "{form:?}: expected UnsupportedFeature, got {:?}",
                other.err()
            ),
        }
    }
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
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    // A refusal is the oracle exiting with an error of its own. Killed by a signal,
    // it crashed, and that is not a verdict on the file.
    assert!(
        output.status.code().is_some(),
        "the oracle crashed on case {label}: {stderr}"
    );
    let result = if output.status.success() {
        let raw = std::fs::read_to_string(&out_path).expect("read the oracle's output");
        Ok(serde_json::from_str(&raw).expect("the oracle writes a JSON array"))
    } else {
        Err(stderr)
    };
    for path in [&model_path, &in_path, &out_path] {
        let _ = std::fs::remove_file(path);
    }
    Some(result)
}

/// The table against the live NAM Core oracle. A case the table says loads has to
/// load there and give the committed output for its gates, value for value. A case
/// it says is refused has to be refused. A gate nam-rs does not implement has to
/// load and give an output that is none of the three committed for its file. Run it
/// after moving the NAM Core submodule. Skips when the oracle binary is not built,
/// as in CI.
#[test]
fn nam_core_agrees_with_the_table() {
    let mut failures = Vec::new();
    let cases = cases();
    for (i, (what, form, file, verdict)) in cases.iter().enumerate() {
        let base = form.base();
        let Some(core) = nam_core(i, file, &base.input()) else {
            eprintln!("skip: oracle binary not built");
            return;
        };
        let problem = match (reference(base, *verdict), verdict, &core) {
            (Some(expected), _, Ok(out)) => {
                (out != &load_samples(expected)).then(|| format!("is not {expected}"))
            }
            (None, Verdict::Refused, Err(_)) => None,
            (None, Verdict::NotImplemented, Ok(out)) => {
                [Verdict::Default, Verdict::Tanh, Verdict::TanhSigmoid]
                    .into_iter()
                    .filter_map(|gate| reference(base, gate))
                    .find(|known| out == &load_samples(known))
                    .map(|known| format!("is {known}, so NAM Core did not run the gate"))
            }
            (_, _, Ok(_)) => Some("NAM Core loaded it".to_string()),
            (_, _, Err(why)) => Some(format!("NAM Core refused it: {}", why.trim())),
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
