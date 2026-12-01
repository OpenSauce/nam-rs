//! Parsing of the on-disk `.nam` file format.
//!
//! A `.nam` file is a JSON object. The fields here mirror NAM's
//! `export_config()` / `export_weights()` output (see crate-level attribution).
//! WaveNet, LSTM, Linear, SlimmableContainer and Sequential architectures are parsed
//! here (see [`ModelConfig`]);
//! the runtime forward passes live in their own modules.

use serde::de::{self, Deserializer};
use serde::Deserialize;

use crate::error::Error;

/// One activation as a `.nam` file specifies it, in an `activation` or
/// `secondary_activation` field.
///
/// NAM A1 writes a bare string (`"Tanh"`); A2 may write a dict
/// (`{"type": "LeakyReLU", "negative_slope": 0.01}`). A layer array's list of
/// them, one per layer, is parsed into one of these per layer. A value that is
/// neither a string nor such a dict is captured as
/// [`ActivationSpec::Unsupported`], which building a [`crate::Model`] refuses with
/// [`crate::Error::UnsupportedFeature`] rather than silently mis-running.
///
/// `#[non_exhaustive]` so a new shape doesn't break downstream `match`es: give a
/// `match` on it a wildcard arm.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ActivationSpec {
    /// A single named activation, with an optional negative slope (LeakyReLU).
    ///
    /// `#[non_exhaustive]` so a new activation parameter doesn't break downstream
    /// code: a pattern on it ends in `..`, and a value comes from parsing a `.nam`
    /// file, not from building the variant.
    #[non_exhaustive]
    Named {
        /// Activation name as the file gives it, e.g. `"Tanh"`, `"ReLU"`, `"SiLU"`.
        /// Any name parses. Building a [`crate::Model`] accepts `Tanh`, `ReLU`,
        /// `Sigmoid`, `LeakyReLU`, `Hardtanh`, `Softsign`, `SiLU`, `Hardswish` and
        /// `Fasttanh`, and refuses every other, NAM Core's `LeakyHardtanh` and
        /// `PReLU` included, with [`crate::Error::UnsupportedActivation`].
        name: String,
        /// LeakyReLU negative slope, if the file specified one. `None` → the
        /// runtime applies NAM's default of `0.01`.
        negative_slope: Option<f32>,
    },
    /// A value that is not one activation: neither a name nor a dict with a
    /// `type`. A number, for instance, or a `null` or a list where a gated layer's
    /// `secondary_activation` has to name one.
    Unsupported(serde_json::Value),
}

impl<'de> Deserialize<'de> for ActivationSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let v = serde_json::Value::deserialize(deserializer)?;
        Ok(match &v {
            serde_json::Value::String(s) => ActivationSpec::Named {
                name: s.clone(),
                negative_slope: None,
            },
            serde_json::Value::Object(map) => match map.get("type") {
                Some(serde_json::Value::String(t)) => match map.get("negative_slope") {
                    // Absent or explicit-null slope → runtime default (0.01).
                    None | Some(serde_json::Value::Null) => ActivationSpec::Named {
                        name: t.clone(),
                        negative_slope: None,
                    },
                    // Present and numeric → use it.
                    Some(slope) if slope.as_f64().is_some() => ActivationSpec::Named {
                        name: t.clone(),
                        negative_slope: slope.as_f64().map(|x| x as f32),
                    },
                    // Present but not a number → malformed; reject rather than silently
                    // defaulting (a corrupt/upstream-format error must not pass silently).
                    Some(_) => ActivationSpec::Unsupported(v.clone()),
                },
                _ => ActivationSpec::Unsupported(v),
            },
            _ => ActivationSpec::Unsupported(v),
        })
    }
}

/// Sample rate assumed when a `.nam` file omits the `sample_rate` field.
///
/// Matches NAM's documented default.
pub const DEFAULT_SAMPLE_RATE: f64 = 48_000.0;

/// A parsed `.nam` model file.
///
/// This is the *file representation* — the raw config + flat weight blob. To run
/// inference, build a [`crate::Model`] from it with
/// [`Model::from_nam`](crate::Model::from_nam).
///
/// `#[non_exhaustive]` so a new field doesn't break downstream code: get one from a
/// loader such as [`NamModel::from_file`], not from a struct literal, and end a
/// pattern on it in `..`. The same holds for every config struct it contains.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NamModel {
    /// The `.nam` format version the file declares, as written (e.g. `"0.5.4"`).
    ///
    /// The loaders accept the versions NAM Core loads, `0.5.0` up to any `0.7.x`,
    /// and refuse every other with [`Error::UnsupportedVersion`], so the version of
    /// a file that parsed is in that range. A `0.7.x` after `0.7.0` is one NAM Core
    /// supports only partially and warns about; it loads here without comment, so
    /// compare this field if you want to tell the user. A nested model carries a
    /// version of its own, held to the same range, and it can be a later `0.7.x`
    /// when this one is not.
    pub version: String,
    /// Model architecture, e.g. `"WaveNet"`.
    pub architecture: String,
    /// Architecture-specific configuration (dispatched on [`Self::architecture`]).
    pub config: ModelConfig,
    /// Flat weight blob, in NAM's `export_weights` order. A WaveNet's final element
    /// is `head_scale`. Stored as `f32` to match NAM Core's inference precision.
    pub weights: Vec<f32>,
    /// Training sample rate. Absent in older files; see [`Self::expected_sample_rate`].
    pub sample_rate: Option<f64>,
    /// Opaque training/gear metadata. Not used for inference.
    pub metadata: Option<serde_json::Value>,
}

/// LSTM configuration (NAM `_export_config`).
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct LstmConfig {
    /// Input width (1 for mono amp models).
    pub input_size: usize,
    /// Hidden state dimension `H`.
    pub hidden_size: usize,
    /// Number of stacked LSTM layers `L`.
    pub num_layers: usize,
}

/// Linear configuration (NAM `_export_config`): an impulse response.
///
/// The file's `weights` are the response itself: `receptive_field` taps, starting
/// with the one applied to the current sample, then one bias when `bias` is set.
/// [`crate::Linear`] has the details.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct LinearConfig {
    /// Length of the impulse response in taps: how many input samples, the current
    /// one included, each output sample is computed from.
    pub receptive_field: usize,
    /// Whether one bias, added to every output sample, follows the taps in the
    /// file's `weights`.
    pub bias: bool,
    /// Input channels. `1` when the file omits it, as in NAM Core. Only `1` runs:
    /// [`crate::Linear::new`] refuses anything else.
    #[serde(default = "one_channel")]
    pub in_channels: usize,
    /// Output channels. `1` when the file omits it, as in NAM Core. Only `1` runs:
    /// [`crate::Linear::new`] refuses anything else.
    #[serde(default = "one_channel")]
    pub out_channels: usize,
}

/// The channel count a Linear config has when the file does not give one.
fn one_channel() -> usize {
    1
}

/// One entry in a [`SlimmableConfig`]: a complete standalone submodel plus the
/// width-dial threshold at which it becomes active.
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct SlimmableSubmodel {
    /// Upper width-dial value this submodel covers (NAM Core `max_value`).
    pub max_value: f32,
    /// The submodel itself — a full standalone `.nam` of any architecture.
    pub model: NamModel,
}

/// `SlimmableContainer` configuration: an ordered list of standalone submodels
/// selected at runtime by a width dial. The container holds no weights of its own.
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct SlimmableConfig {
    /// Submodels in ascending `max_value` order; the last is the full-width model.
    pub submodels: Vec<SlimmableSubmodel>,
}

/// `Sequential` configuration: complete models run in series, each on the output of
/// the one before it. The wrapper holds no weights of its own.
///
/// Every child is a whole `.nam` file in its own right, with its own version,
/// architecture, config and weights, and may be of any architecture, another
/// Sequential included. Python trainer releases up to and including 0.13.0, the
/// latest at the time of writing, export bare child configs instead, with every
/// child's weights concatenated at the top level. NAM Core does not read that
/// layout and neither does this crate: such a file fails to parse. The trainer's
/// `main` branch writes the complete-child layout.
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SequentialConfig {
    /// The child models, in the order the audio passes through them.
    pub models: Vec<NamModel>,
}

impl<'de> Deserialize<'de> for SequentialConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        /// What NAM Core requires of each child before it builds one.
        const REQUIRED: [&str; 4] = ["version", "architecture", "config", "weights"];

        #[derive(Deserialize)]
        struct Raw {
            models: Vec<serde_json::Value>,
        }

        let raw = Raw::deserialize(deserializer)?;
        let models = raw
            .models
            .into_iter()
            .enumerate()
            .map(|(i, child)| {
                // Said here, by name, because the typed parse would only report
                // whichever key it missed first, and a file in the old layout is
                // a real thing to be handed.
                if !REQUIRED.iter().all(|key| child.get(key).is_some()) {
                    return Err(de::Error::custom(format!(
                        "Sequential child {i} is not a complete model with version, \
                         architecture, config and weights (the layout of bare child \
                         configs and concatenated top-level weights, which Python \
                         trainer releases up to 0.13.0 export, is not supported)"
                    )));
                }
                serde_json::from_value(child).map_err(de::Error::custom)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { models })
    }
}

/// Architecture-specific configuration, tagged by `NamModel.architecture`.
///
/// `#[non_exhaustive]` so a new architecture doesn't break downstream `match`es:
/// give a `match` on it a wildcard arm.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ModelConfig {
    /// WaveNet: a stack of dilated-convolution layer-arrays. Runnable via
    /// [`crate::WaveNet`].
    WaveNet(WaveNetConfig),
    /// LSTM: stacked recurrent layers plus a linear head.
    Lstm(LstmConfig),
    /// Linear: an impulse response. Runnable via [`crate::Linear`].
    Linear(LinearConfig),
    /// SlimmableContainer: a width-selectable set of standalone submodels.
    Slimmable(SlimmableConfig),
    /// Sequential: complete child models run in series.
    Sequential(SequentialConfig),
}

/// The oldest `.nam` format version the loaders accept, as `[major, minor, patch]`.
/// NAM Core's `EARLIEST_SUPPORTED_NAM_FILE_VERSION`.
const EARLIEST_SUPPORTED_VERSION: [i32; 3] = [0, 5, 0];

/// The newest `.nam` format version NAM Core supports in full, its
/// `LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION`. A later patch of the same minor still
/// loads; see [`is_supported_version`].
const LATEST_FULLY_SUPPORTED_VERSION: [i32; 3] = [0, 7, 0];

/// Splits a version into `[major, minor, patch]`, or `None` when it is not three
/// dot-separated runs of ASCII digits that each fit an `i32`.
///
/// That is what NAM Core reads: it matches the string against `^\d+\.\d+\.\d+$`,
/// then takes each component with `std::stoi`, which fails on one too large for an
/// `int`. Leading zeros pass. A sign, whitespace, a `v` prefix, a pre-release suffix
/// or a fourth component do not.
fn parse_version(version: &str) -> Option<[i32; 3]> {
    let mut components = version.split('.');
    let mut parsed = [0; 3];
    for slot in &mut parsed {
        let component = components.next()?;
        if component.is_empty() || !component.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        *slot = component.parse().ok()?;
    }
    components.next().is_none().then_some(parsed)
}

/// Whether NAM Core loads a `.nam` file that declares this version: its
/// `is_version_supported` (`NAM/get_dsp.cpp`, v0.6.0).
///
/// NAM Core gives one of three answers. *Yes* runs from the earliest supported
/// version to the latest fully supported one. *Partial* is a later patch of the
/// latest minor: NAM Core prints a warning and loads the file all the same. A
/// library has nowhere to print, so both are `true` here. *No* is everything else:
/// older than the earliest, a newer minor, a newer major, or a string
/// [`parse_version`] cannot read.
fn is_supported_version(version: &str) -> bool {
    let Some(parsed) = parse_version(version) else {
        return false;
    };
    let [major, minor, _] = parsed;
    let [latest_major, latest_minor, _] = LATEST_FULLY_SUPPORTED_VERSION;
    // Arrays compare component by component, major first.
    parsed >= EARLIEST_SUPPORTED_VERSION && major <= latest_major && minor <= latest_minor
}

/// The first version in `file` that [`is_supported_version`] refuses: the file's
/// own, then those of the models nested in it, in file order. NAM Core checks them
/// in that order too, each nested model as it is built.
///
/// A nested model is looked for only where the file's architecture reads one, in a
/// WaveNet's `condition_dsp`, a SlimmableContainer's submodels and a Sequential's
/// children, so a stray key that nothing parses is not held to a version. A model
/// with no `version` string has nothing to refuse here, and the typed parse reports
/// it.
fn first_unsupported_version(file: &serde_json::Value) -> Option<&str> {
    let version = file.get("version")?.as_str()?;
    if !is_supported_version(version) {
        return Some(version);
    }
    let config = file.get("config")?;
    match file.get("architecture")?.as_str()? {
        "WaveNet" => first_unsupported_version(config.get("condition_dsp")?),
        "SlimmableContainer" => config
            .get("submodels")?
            .as_array()?
            .iter()
            .filter_map(|submodel| submodel.get("model"))
            .find_map(first_unsupported_version),
        "Sequential" => config
            .get("models")?
            .as_array()?
            .iter()
            .find_map(first_unsupported_version),
        _ => None,
    }
}

impl<'de> Deserialize<'de> for NamModel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        // Parse the file shape with `config` left raw, then dispatch on
        // `architecture` to type it. This reads the sibling `architecture` field,
        // which `#[serde(deserialize_with)]` on a single field cannot do.
        #[derive(Deserialize)]
        struct Raw {
            version: String,
            architecture: String,
            config: serde_json::Value,
            weights: Vec<f32>,
            #[serde(default)]
            sample_rate: Option<f64>,
            #[serde(default)]
            metadata: Option<serde_json::Value>,
        }

        let raw = Raw::deserialize(deserializer)?;
        // The loaders refuse an unsupported version with a typed error before they
        // get here. This covers a `NamModel` deserialized any other way, and the
        // models nested in it. `config` is still raw, so nothing whose shape
        // depends on the version has been read yet.
        if !is_supported_version(&raw.version) {
            return Err(de::Error::custom(Error::UnsupportedVersion(raw.version)));
        }
        let config = match raw.architecture.as_str() {
            "WaveNet" => {
                let raw_wn: RawWaveNetConfig =
                    serde_json::from_value(raw.config).map_err(de::Error::custom)?;
                ModelConfig::WaveNet(raw_wn.normalize().map_err(de::Error::custom)?)
            }
            "LSTM" => {
                ModelConfig::Lstm(serde_json::from_value(raw.config).map_err(de::Error::custom)?)
            }
            "Linear" => {
                ModelConfig::Linear(serde_json::from_value(raw.config).map_err(de::Error::custom)?)
            }
            "SlimmableContainer" => ModelConfig::Slimmable(
                serde_json::from_value(raw.config).map_err(de::Error::custom)?,
            ),
            "Sequential" => ModelConfig::Sequential(
                serde_json::from_value(raw.config).map_err(de::Error::custom)?,
            ),
            other => {
                return Err(de::Error::custom(format!(
                    "unsupported model architecture: {other:?}"
                )))
            }
        };

        Ok(NamModel {
            version: raw.version,
            architecture: raw.architecture,
            config,
            weights: raw.weights,
            sample_rate: raw.sample_rate,
            metadata: raw.metadata,
        })
    }
}

/// Deserialize a field without letting its failure sink the whole struct.
///
/// [`Metadata`] is parsed all-or-nothing by `serde_json::from_value`, so one field
/// with an unexpected shape would otherwise discard *every* other field along with
/// it (see [`NamModel::metadata_typed`], which falls back to `Default`). Each field
/// therefore absorbs its own error and yields `None` instead.
///
/// This covers a value of the wrong *shape* — `"date": "last Tuesday"`, a numeric
/// `"gear_type"` — which is the case that would otherwise cost us the calibration
/// numbers the DSP path depends on. It is not needed for an explicit `null` or for
/// an integer where the schema says float (real files write `"input_level_dbu": 15`):
/// plain `#[serde(default)] Option<T>` already handles both, and did before this
/// existed.
fn lenient<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: for<'a> Deserialize<'a>,
{
    // Buffer into a `Value` first: that always succeeds for well-formed JSON, and
    // lets the fallible typed conversion happen where we can swallow the error.
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(serde_json::from_value(value).ok())
}

/// The calendar timestamp NAM stamps into `metadata.date` when the model is
/// exported. No timezone is recorded, so treat it as a naive local timestamp.
///
/// Field order makes the derived [`Ord`] chronological, so a list of models sorts
/// newest-last by date. Across authors that ordering is approximate — each stamp is
/// local wall-clock time in whatever zone the trainer ran in.
///
/// The ranges below are what NAM writes; values are taken verbatim from the file and
/// are not range-checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Deserialize)]
#[non_exhaustive]
pub struct Date {
    /// Calendar year, e.g. `2026`.
    pub year: i32,
    /// Month of year, `1..=12`.
    pub month: u32,
    /// Day of month, `1..=31`.
    pub day: u32,
    /// Hour on a 24-hour clock, `0..=23`.
    pub hour: u32,
    /// Minute of the hour, `0..=59`.
    pub minute: u32,
    /// Second of the minute, `0..=59`.
    pub second: u32,
}

/// The fields NAM may write into a `.nam` file's `metadata` block.
///
/// **None of this reaches the forward pass** — it is descriptive only, for display
/// and routing decisions. All fields are optional: older or minimal files omit the
/// block entirely, and each field is parsed leniently, so one malformed entry never
/// costs you the others. Unknown keys are ignored.
///
/// For comparison, NAM's C++ `NeuralAmpModelerCore` types only the three
/// calibration numbers (`loudness`, `input_level_dbu`, `output_level_dbu`) and
/// leaves the rest as an untyped JSON blob for each host to re-derive.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[non_exhaustive]
pub struct Metadata {
    /// How loud the model is against NAM's standardized input, in dBFS (NAM's
    /// `loudness`).
    ///
    /// This is plain RMS — the trainer computes `20·log10(sqrt(mean(y²)))` — not a
    /// perceptual measure. It is **not** LUFS: no K-weighting, no gating. Two models
    /// with the same `loudness` but different spectra will not match perceptually, so
    /// don't feed this number to a loudness target that expects ITU-R BS.1770.
    #[serde(default, deserialize_with = "lenient")]
    pub loudness: Option<f32>,
    /// Analog level (dBu) corresponding to 0 dBFS at the model input.
    #[serde(default, deserialize_with = "lenient")]
    pub input_level_dbu: Option<f32>,
    /// Analog level (dBu) corresponding to 0 dBFS at the model output.
    #[serde(default, deserialize_with = "lenient")]
    pub output_level_dbu: Option<f32>,
    /// NAM's own estimate, in `0.0..=1.0`, of "how much gain / compression does the
    /// model seem to have" — derived by the trainer from the model's response across
    /// a sweep of input levels, not a knob position on the modelled gear.
    #[serde(default, deserialize_with = "lenient")]
    pub gain: Option<f32>,
    /// Human-readable model name chosen by its author. Often more descriptive than
    /// the filename, which is whatever the file happens to have been saved as.
    #[serde(default, deserialize_with = "lenient")]
    pub name: Option<String>,
    /// Who captured the model.
    #[serde(default, deserialize_with = "lenient")]
    pub modeled_by: Option<String>,
    /// Manufacturer of the modelled gear, e.g. `"Marshall"`.
    #[serde(default, deserialize_with = "lenient")]
    pub gear_make: Option<String>,
    /// Model of the modelled gear, e.g. `"JMP-50"`.
    #[serde(default, deserialize_with = "lenient")]
    pub gear_model: Option<String>,
    /// What kind of gear was captured, and — crucially — how much of the signal
    /// chain the capture covers.
    ///
    /// This is a `String` rather than an enum on purpose: there is no single
    /// vocabulary, and the vocabularies move. NAM's trainer writes `amp`, `pedal`,
    /// `pedal_amp`, `amp_cab`, `amp_pedal_cab`, `preamp`, `studio`; TONE3000 writes
    /// `amp`, `amp-cab`, `pedal`, `outboard`, `cab`, `space`, `experimental`, plus
    /// the deprecated-but-permanently-accepted `full-rig` and `ir`. Only `amp` and
    /// `pedal` are common to both, and TONE3000 has already retired values that
    /// exist in files on disk. An enum over either set would reject real files.
    /// Use [`Metadata::includes_cab`] rather than matching by hand.
    #[serde(default, deserialize_with = "lenient")]
    pub gear_type: Option<String>,
    /// Character of the captured tone. NAM's vocabulary is `clean`, `overdrive`,
    /// `crunch`, `hi_gain`, `fuzz`; a `String` for the same reason as
    /// [`Self::gear_type`] (values like `"bass"` and `"T3K-Null"` occur in the wild).
    #[serde(default, deserialize_with = "lenient")]
    pub tone_type: Option<String>,
    /// Which trainer produced the file, when it says, e.g. `"TONE3000"`.
    #[serde(default, deserialize_with = "lenient")]
    pub trainer: Option<String>,
    /// When the model was exported.
    #[serde(default, deserialize_with = "lenient")]
    pub date: Option<Date>,
    /// The trainer's own record of the training run — latency calibration, data
    /// checks, settings. Deliberately left untyped: the shape is trainer- and
    /// version-specific and carries no stability guarantee.
    #[serde(default)]
    pub training: Option<serde_json::Value>,
}

impl Metadata {
    /// Whether the capture includes a speaker cabinet, as far as
    /// [`Self::gear_type`] says.
    ///
    /// This is the question that matters for signal routing: stacking an impulse
    /// response on top of a model that already has a cab in it means two cabs in
    /// series, which sounds wrong. `Some(true)` says the cab is already baked in, so
    /// don't add an IR. `Some(false)` says only that this capture stops before the
    /// speaker — whether an IR belongs *directly* after it still depends on the rest
    /// of your chain, since a `pedal` or `outboard` capture wants an amp next, not a
    /// cab.
    ///
    /// Recognized are the values NAM's trainer and TONE3000 actually write, plus any
    /// value naming `cab` as one of its `_`-separated components (so a future
    /// `"pedal_amp_cab"` classifies without a code change). `cab` is matched as a
    /// whole token, never a substring, so `"cable"` and `"cabless"` don't read as
    /// cab-inclusive. Matching ignores case, surrounding whitespace, and `-` vs `_`,
    /// so TONE3000's `"full-rig"` and a hypothetical `"full_rig"` agree.
    ///
    /// Anything else returns `None` — callers get "unknown" rather than a guess.
    ///
    /// The token rule has a known limit: a *negated* spelling like `"amp_no_cab"`
    /// still reads as cab-inclusive, since `cab` is one of its tokens. Neither
    /// vocabulary forms values that way, and detecting negation in free text is
    /// guesswork of the kind this function exists to avoid — so it is documented
    /// rather than defended against.
    ///
    /// The answer is only ever as good as the file: `gear_type` is author-supplied
    /// and real captures do mislabel themselves (a file named `...-FullRig.nam`
    /// tagged `gear_type: "amp"`). Treat it as a default to offer, not a fact to act
    /// on silently.
    ///
    /// NAM's `"studio"` is deliberately `None`: NAM documents the value nowhere, and
    /// it reads equally well as "studio outboard gear" (no speaker — which is what
    /// TONE3000 calls `outboard`) or "studio-recorded chain" (speaker included).
    /// Guessing wrong would silently route audio through one cab too many, or none
    /// at all, so we decline to guess.
    ///
    /// ```
    /// # use nam_rs::Metadata;
    /// let md = Metadata::default();
    /// assert_eq!(md.includes_cab(), None); // no gear_type recorded
    /// ```
    #[must_use]
    pub fn includes_cab(&self) -> Option<bool> {
        let normalized = self
            .gear_type
            .as_deref()?
            .trim()
            .to_ascii_lowercase()
            .replace('-', "_");
        match normalized.as_str() {
            // Everything that stops at or before the power amp's output jack.
            // `outboard` is TONE3000's term for rack/desk gear, which has no speaker;
            // `space` is its room/reverb category, which likewise isn't a guitar cab.
            "amp" | "preamp" | "pedal" | "pedal_amp" | "outboard" | "space" => Some(false),
            // A whole recorded chain, speaker (and mic) baked in. TONE3000 documents
            // `full-rig` as a deprecated alias for `amp-cab`, so this is their
            // classification, not our inference. Their `ir` category (also
            // deprecated, superseded by `format=ir`) is a cab response captured
            // directly — a cab by definition.
            "full_rig" | "ir" => Some(true),
            // `amp_cab`/`amp-cab`, `cab`, `amp_pedal_cab`, and any future spelling
            // that names a cab as one of its components. Match `cab` as a whole
            // `_`-separated token, never a substring: `"cable"` and `"cabless"` both
            // contain "cab" while meaning something else entirely, and a false
            // `Some(true)` tells the caller to drop an IR the model needs.
            other if other.split('_').any(|token| token == "cab") => Some(true),
            // Unknown: NAM's undocumented `studio` (see above) and TONE3000's
            // `experimental`, which promises nothing about the signal chain.
            _ => None,
        }
    }
}

impl NamModel {
    /// Read and parse a `.nam` model from a file on disk.
    ///
    /// Convenience over [`std::fs::read_to_string`] + [`Self::from_json_str`].
    /// Returns [`Error::Io`] if the file can't be read as UTF-8 text, or
    /// [`Error::Json`] if its contents aren't valid `.nam` JSON. A file version
    /// outside the supported range returns [`Error::UnsupportedVersion`], and an
    /// unknown architecture returns [`Error::UnsupportedArchitecture`].
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        Self::parse(std::fs::read_to_string(path)?.as_bytes())
    }

    /// Parse a `.nam` model from a JSON string already in memory.
    ///
    /// Returns [`Error::Json`] if the text isn't valid `.nam` JSON,
    /// [`Error::UnsupportedVersion`] when the file, or a model nested in it,
    /// declares a version outside the supported range, or
    /// [`Error::UnsupportedArchitecture`] when the file declares an architecture
    /// this crate does not support. If you hold bytes rather than a `&str`, use
    /// [`Self::from_slice`] instead of converting them.
    pub fn from_json_str(json: &str) -> Result<Self, Error> {
        Self::parse(json.as_bytes())
    }

    /// Parse a `.nam` model from raw bytes already in memory — a download, an
    /// archive entry, an [`include_bytes!`] blob.
    ///
    /// A `.nam` file is UTF-8 JSON, and the bytes are parsed as they stand: no
    /// intermediate `String` is built, so there is no need to go through
    /// [`String::from_utf8`] to reach [`Self::from_json_str`].
    ///
    /// Fails exactly as [`Self::from_json_str`] does on the same document:
    /// [`Error::Json`] if the bytes aren't valid `.nam` JSON,
    /// [`Error::UnsupportedVersion`] for a version outside the supported range, or
    /// [`Error::UnsupportedArchitecture`] when the file declares an architecture
    /// this crate does not support. Bytes that are not valid UTF-8 are not valid
    /// JSON, and are reported as [`Error::Json`] too.
    ///
    /// ```
    /// use nam_rs::NamModel;
    ///
    /// let bytes: &[u8] = br#"{
    ///     "version": "0.5.4", "architecture": "LSTM",
    ///     "config": { "input_size": 1, "hidden_size": 8, "num_layers": 1 },
    ///     "weights": [0.0]
    /// }"#;
    ///
    /// let file = NamModel::from_slice(bytes)?;
    /// assert_eq!(file.architecture, "LSTM");
    /// # Ok::<(), nam_rs::Error>(())
    /// ```
    pub fn from_slice(bytes: &[u8]) -> Result<Self, Error> {
        Self::parse(bytes)
    }

    /// Read and parse a `.nam` model from any [`std::io::Read`] source.
    ///
    /// This is a convenience, not a fast path. It reads `reader` to its end into
    /// a temporary buffer that starts empty and grows as it fills, then parses
    /// that buffer as [`Self::from_slice`] does. Reading into a `Vec<u8>` yourself
    /// and calling [`Self::from_slice`] is never slower, and is faster whenever
    /// you already hold the bytes (it skips the copy) or know the length up front
    /// (it skips the regrowth) — so don't wrap bytes in a [`std::io::Cursor`] to
    /// call this.
    ///
    /// The whole input must be one `.nam` document, and the call blocks until the
    /// reader reports end-of-input. The buffer is unbounded: cap an untrusted
    /// source with [`std::io::Read::take`]. A `&mut R` is itself a reader, so pass
    /// one to keep ownership of yours.
    ///
    /// Returns [`Error::Io`] if the reader fails, carrying its error unchanged.
    /// Otherwise fails exactly as [`Self::from_slice`] does on the bytes read:
    /// [`Error::Json`] if they aren't valid `.nam` JSON (including bytes that are
    /// not UTF-8), [`Error::UnsupportedVersion`] for a version outside the
    /// supported range, or [`Error::UnsupportedArchitecture`] for an architecture
    /// this crate does not support.
    ///
    /// ```no_run
    /// use nam_rs::NamModel;
    ///
    /// // e.g. `my-tool < model.nam`
    /// let file = NamModel::from_reader(std::io::stdin().lock())?;
    /// # Ok::<(), nam_rs::Error>(())
    /// ```
    pub fn from_reader<R: std::io::Read>(mut reader: R) -> Result<Self, Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        Self::parse(&bytes)
    }

    /// Turns one `.nam` document into a [`NamModel`]. Every public loader ends
    /// here and none calls `serde_json` itself, so they cannot drift apart in what
    /// they accept or how they fail.
    ///
    /// Bytes are the common denominator: a byte caller needs no `String` and a
    /// `&str` caller converts for free.
    ///
    /// Input that is not UTF-8 is [`Error::Json`], and it is the `Value` pass below
    /// that guarantees it: that pass reads every string in the document. The typed
    /// parse alone would not, because `serde_json` skips the string values of fields
    /// it ignores without validating them.
    fn parse(json: &[u8]) -> Result<Self, Error> {
        let value: serde_json::Value = serde_json::from_slice(json)?;
        // Name an unsupported version before the typed parse gets to it, the file's
        // or a nested model's. From there it could only surface as an opaque
        // `Error::Json`, and more likely as a complaint about a field, since a file
        // of another version need not have the shape the typed parse expects. NAM
        // Core checks the version before the architecture too.
        if let Some(version) = first_unsupported_version(&value) {
            return Err(Error::UnsupportedVersion(version.to_owned()));
        }
        // Name an unknown architecture before the typed parse gets to it, likewise.
        if let Some(architecture) = value.get("architecture").and_then(|value| value.as_str()) {
            if !matches!(
                architecture,
                "WaveNet" | "LSTM" | "Linear" | "SlimmableContainer" | "Sequential"
            ) {
                return Err(Error::UnsupportedArchitecture(architecture.to_owned()));
            }
        }

        Ok(serde_json::from_slice(json)?)
    }

    /// The sample rate, in Hz, the model expects its input to be at — falling back
    /// to [`DEFAULT_SAMPLE_RATE`] when the file does not specify one.
    ///
    /// **You must feed the model audio at this rate.** `nam-rs` runs the forward pass
    /// at whatever rate you hand it and does *not* resample. A model captured at one
    /// rate fed audio at another produces silently wrong output: its dilations and
    /// recurrence are defined in samples, not seconds. If your host runs at a
    /// different rate, resample to this rate before [`crate::Model::process_buffer`]
    /// and back afterwards — resampling is the caller's responsibility. Mirrors NAM
    /// Core's `GetExpectedSampleRate()`.
    ///
    /// A Sequential that states no rate of its own takes its children's, as in NAM
    /// Core: the rate of the first child that has one, and the default only when
    /// none does. The children cannot disagree, because
    /// [`Model::from_nam`](crate::Model::from_nam) refuses a chain whose stated
    /// rates differ.
    #[must_use]
    pub fn expected_sample_rate(&self) -> f64 {
        match &self.config {
            ModelConfig::Sequential(_) => {
                self.resolved_sample_rate().unwrap_or(DEFAULT_SAMPLE_RATE)
            }
            _ => self.sample_rate.unwrap_or(DEFAULT_SAMPLE_RATE),
        }
    }

    /// The sample rate the file states, or `None` where NAM Core takes the rate as
    /// unknown: the file states no `sample_rate`, or states `-1`, which is the value
    /// NAM Core holds for a rate it does not know.
    ///
    /// The load checks that compare a nested model's rate with that of the model
    /// around it read this and not [`Self::expected_sample_rate`]. NAM Core compares
    /// what the files state, and the 48 kHz assumed there would turn an unknown rate
    /// into one that agrees with 48 kHz and disagrees with every other. (For the
    /// nested model's side they read [`Self::resolved_sample_rate`], which is this
    /// for every architecture but a Sequential.)
    pub(crate) fn known_sample_rate(&self) -> Option<f64> {
        const UNKNOWN: f64 = -1.0;
        self.sample_rate.filter(|&rate| rate != UNKNOWN)
    }

    /// The sample rate this model presents to a model it is nested in: NAM Core's
    /// `GetExpectedSampleRate()`, with `None` for its unknown rate.
    ///
    /// That is the rate the file states ([`Self::known_sample_rate`]) for every
    /// architecture but one. A Sequential that states none takes the rate of its
    /// first child that presents one (`resolve_expected_sample_rate` in NAM Core's
    /// `sequential.cpp`), so a parent that compares rates has to compare this and
    /// not the file's own field.
    pub(crate) fn resolved_sample_rate(&self) -> Option<f64> {
        match (self.known_sample_rate(), &self.config) {
            (None, ModelConfig::Sequential(cfg)) => {
                cfg.models.iter().find_map(Self::resolved_sample_rate)
            }
            (rate, _) => rate,
        }
    }

    /// The file's descriptive [`Metadata`] — name, gear, tone, trainer, date, loudness
    /// and calibration levels — parsed from the raw `metadata` block in one shot.
    ///
    /// Returns defaults (every field `None`) when the file has no metadata block.
    /// Fields the block omits are `None`; keys we don't type are ignored, and remain
    /// reachable on [`Self::metadata`]. Parsing is per-field lenient, so a single
    /// malformed entry costs only itself.
    ///
    /// Prefer this over the single-field accessors ([`Self::loudness`], etc.) when you
    /// want several fields: each single-field accessor re-clones and re-parses the raw
    /// JSON, whereas this parses once. (All are cold-path / load-time, so neither is on
    /// the audio thread.)
    #[must_use]
    pub fn metadata_typed(&self) -> Metadata {
        match &self.metadata {
            Some(v) => serde_json::from_value(v.clone()).unwrap_or_default(),
            None => Metadata::default(),
        }
    }

    /// Output loudness in dBFS RMS, if the file records it — see
    /// [`Metadata::loudness`], and note it is not LUFS.
    #[must_use]
    pub fn loudness(&self) -> Option<f32> {
        self.metadata_typed().loudness
    }

    /// Input calibration level in dBu (analog level at 0 dBFS in), if present.
    #[must_use]
    pub fn input_level_dbu(&self) -> Option<f32> {
        self.metadata_typed().input_level_dbu
    }

    /// Whether this capture already includes a speaker cabinet — see
    /// [`Metadata::includes_cab`] for the details and the `None` case.
    ///
    /// Use this to decide whether to put an impulse response after the model: a
    /// cab-inclusive capture followed by an IR puts two cabs in series.
    #[must_use]
    pub fn includes_cab(&self) -> Option<bool> {
        self.metadata_typed().includes_cab()
    }

    /// Output calibration level in dBu (analog level at 0 dBFS out), if present.
    #[must_use]
    pub fn output_level_dbu(&self) -> Option<f32> {
        self.metadata_typed().output_level_dbu
    }
}

/// Activation gating mode for a WaveNet layer (NAMCore `GatingMode`).
///
/// `#[non_exhaustive]` so a new mode doesn't break downstream `match`es: give a
/// `match` on it a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GatingMode {
    /// No gating: `out = activation(z)`.
    None,
    /// Gated: `out = primary(z_a) * secondary(z_b)` (classic `tanh*sigmoid`).
    Gated,
    /// Blended: `out = α·primary(z_a) + (1-α)·z_a`, `α = secondary(z_b)`.
    Blended,
}

impl GatingMode {
    /// Parse a NAMCore gating-mode name (`"none"`/`"gated"`/`"blended"`).
    pub(crate) fn from_name(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(Self::None),
            "gated" => Ok(Self::Gated),
            "blended" => Ok(Self::Blended),
            other => Err(format!("unknown gating_mode: {other:?}")),
        }
    }
}

/// A layer's residual 1×1 (`layer1x1`): maps the activated bottleneck back to
/// `channels`. Active by default (the A1 `_1x1`).
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Layer1x1Config {
    /// Whether the 1×1 is present (inactive ⇒ identity residual, needs bottleneck==channels).
    pub active: bool,
    /// Grouped-conv group count (1 = dense).
    pub groups: usize,
}

/// Read an optional unsigned-int field off a JSON object as `usize`. `None` when
/// the key is absent or not a non-negative integer. Centralizes the
/// `get(key).and_then(as_u64).map(as usize)` shape used across the config decoders.
fn opt_usize(o: &serde_json::Value, key: &str) -> Option<usize> {
    o.get(key).and_then(|x| x.as_u64()).map(|x| x as usize)
}

impl Layer1x1Config {
    pub(crate) fn from_json(v: Option<&serde_json::Value>) -> Self {
        match v {
            None => Self {
                active: true,
                groups: 1,
            },
            Some(o) => Self {
                active: o.get("active").and_then(|x| x.as_bool()).unwrap_or(true),
                groups: opt_usize(o, "groups").unwrap_or(1),
            },
        }
    }
}

/// A layer's head 1×1 (`head1x1`): an optional 1×1 producing this layer's head
/// contribution. Inactive by default (then the head contribution is the activated
/// bottleneck directly).
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Head1x1Config {
    /// Whether the head 1×1 is present.
    pub active: bool,
    /// Output channels (defaults to `channels` when active and unspecified).
    pub out_channels: Option<usize>,
    /// Grouped-conv group count.
    pub groups: usize,
}

impl Head1x1Config {
    pub(crate) fn from_json(v: Option<&serde_json::Value>) -> Self {
        match v {
            None => Self {
                active: false,
                out_channels: None,
                groups: 1,
            },
            Some(o) => Self {
                active: o.get("active").and_then(|x| x.as_bool()).unwrap_or(false),
                out_channels: opt_usize(o, "out_channels"),
                groups: opt_usize(o, "groups").unwrap_or(1),
            },
        }
    }
}

/// One FiLM block (`*_pre_film` / `*_post_film`): conditions a scale (+ optional
/// shift) from the conditioning signal. Absent or `false` ⇒ inactive.
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct FilmConfig {
    /// Whether this FiLM site is applied.
    pub active: bool,
    /// Whether it adds a shift term (else scale-only).
    pub shift: bool,
    /// Grouped-conv group count for the conditioning 1×1.
    pub groups: usize,
}

impl FilmConfig {
    /// The inactive default (absent key or explicit `false`).
    pub const INACTIVE: Self = Self {
        active: false,
        shift: false,
        groups: 1,
    };

    pub(crate) fn from_json(v: Option<&serde_json::Value>) -> Self {
        match v {
            None => Self::INACTIVE,
            Some(serde_json::Value::Bool(false)) => Self::INACTIVE,
            Some(o) => Self {
                active: o.get("active").and_then(|x| x.as_bool()).unwrap_or(true),
                shift: o.get("shift").and_then(|x| x.as_bool()).unwrap_or(true),
                groups: opt_usize(o, "groups").unwrap_or(1),
            },
        }
    }
}

/// Post-stack head (`config.head`): a stack of `activation → Conv1D` applied after
/// the layer-arrays. `None` for A1 / current A2 defaults.
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PostStackHeadConfig {
    /// Hidden channel count between head convs.
    pub channels: usize,
    /// Final output channels.
    pub out_channels: usize,
    /// Per-conv kernel sizes (one conv per entry).
    pub kernel_sizes: Vec<usize>,
    /// Activation applied before each head conv.
    pub activation: ActivationSpec,
}

/// WaveNet configuration: layer-arrays, optional post-stack head + condition DSP,
/// and the output scale. Per-layer quantities are normalized into `Vec`s.
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct WaveNetConfig {
    /// One config per layer-array.
    pub layers: Vec<LayerArrayConfig>,
    /// Optional post-stack head (`config.head`).
    pub post_stack_head: Option<PostStackHeadConfig>,
    /// Output gain (note: the runtime value is the trailing weight).
    pub head_scale: f32,
    /// Input channels (default 1).
    pub in_channels: usize,
    /// Optional nested conditioning DSP. It parses with whatever `sample_rate` it
    /// states, and building a model then refuses one that is not at this WaveNet's
    /// rate: see "Sample rate" in the crate-level docs.
    pub condition_dsp: Option<Box<NamModel>>,
}

#[derive(serde::Deserialize)]
struct RawWaveNetConfig {
    layers: Vec<RawLayerArrayConfig>,
    #[serde(default)]
    head: Option<serde_json::Value>,
    head_scale: f32,
    #[serde(default)]
    in_channels: Option<usize>,
    #[serde(default)]
    condition_dsp: Option<serde_json::Value>,
}

impl RawWaveNetConfig {
    fn normalize(self) -> Result<WaveNetConfig, String> {
        let layers = self
            .layers
            .into_iter()
            .map(RawLayerArrayConfig::normalize)
            .collect::<Result<Vec<_>, _>>()?;

        let post_stack_head = match self.head {
            Some(h) if !h.is_null() => {
                let channels =
                    h.get("channels")
                        .and_then(|x| x.as_u64())
                        .ok_or("post-stack head missing channels")? as usize;
                let out_channels = h
                    .get("out_channels")
                    .and_then(|x| x.as_u64())
                    .ok_or("post-stack head missing out_channels")?
                    as usize;
                let kernel_sizes: Vec<usize> = h
                    .get("kernel_sizes")
                    .and_then(|x| x.as_array())
                    .ok_or("post-stack head missing kernel_sizes")?
                    .iter()
                    .map(|k| {
                        k.as_u64()
                            .map(|v| v as usize)
                            .ok_or("kernel_sizes entry not an int".to_string())
                    })
                    .collect::<Result<_, _>>()?;
                let activation = serde_json::from_value::<ActivationSpec>(
                    h.get("activation")
                        .cloned()
                        .unwrap_or(serde_json::Value::Null),
                )
                .map_err(|e| e.to_string())?;
                Some(PostStackHeadConfig {
                    channels,
                    out_channels,
                    kernel_sizes,
                    activation,
                })
            }
            _ => None,
        };

        let condition_dsp = match self.condition_dsp {
            Some(v) if !v.is_null() => {
                let m = serde_json::from_value::<NamModel>(v).map_err(|e| e.to_string())?;
                Some(Box::new(m))
            }
            _ => None,
        };

        Ok(WaveNetConfig {
            layers,
            post_stack_head,
            head_scale: self.head_scale,
            in_channels: self.in_channels.unwrap_or(1),
            condition_dsp,
        })
    }
}

/// Configuration for one WaveNet layer-array, normalized so every per-layer
/// quantity is a `Vec` of length `dilations.len()`. Built from the on-disk JSON by
/// the internal `RawLayerArrayConfig::normalize`; A1 files fill the A2 fields with
/// defaults.
///
/// `#[non_exhaustive]` so a new config key doesn't break downstream code: read it
/// from a parsed [`NamModel`], not from a struct literal.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LayerArrayConfig {
    /// Input channels into the array (1 for the first array).
    pub input_size: usize,
    /// Conditioning signal width.
    pub condition_size: usize,
    /// Hidden channel count between layers.
    pub channels: usize,
    /// Internal per-layer width (defaults to `channels`).
    pub bottleneck: usize,
    /// Per-layer dilation factors; its length defines the number of layers.
    pub dilations: Vec<usize>,
    /// Per-layer dilated-conv kernel sizes (length == `dilations.len()`).
    pub kernel_sizes: Vec<usize>,
    /// Per-layer primary activations (length == `dilations.len()`).
    pub activations: Vec<ActivationSpec>,
    /// Per-layer gating modes (length == `dilations.len()`).
    pub gating_modes: Vec<GatingMode>,
    /// Per-layer gate activations: what a GATED or BLENDED layer passes its gate
    /// channels through. Length == `dilations.len()`.
    ///
    /// This is the file's `secondary_activation` where NAM Core reads that key,
    /// which is for a layer that `gating_mode` gates, and `Named{"Sigmoid"}`
    /// everywhere else: for such a layer when the key is absent, for a layer with
    /// no gate whatever the file holds there, and for every layer of an array that
    /// has no `gating_mode`, where the older `gated` key decides and a gate is
    /// always a Sigmoid. (When an array has both keys, `gating_mode` is the one
    /// that counts, as in NAM Core.)
    ///
    /// An element is [`ActivationSpec::Unsupported`] where a gated layer's value
    /// is not one activation: a `null`, a number, or, under a single
    /// `gating_mode`, a list, which is then repeated for every layer. Building a
    /// [`crate::Model`] refuses such a file, as NAM Core does.
    pub secondary_activations: Vec<ActivationSpec>,
    /// Grouped-conv groups for the dilated conv.
    pub groups_input: usize,
    /// Grouped-conv groups for the input mixer.
    pub groups_input_mixin: usize,
    /// Head rechannel output width.
    pub head_size: usize,
    /// Head rechannel kernel size (1 for A1; e.g. 16 for A2 conv heads).
    pub head_kernel_size: usize,
    /// Head rechannel dilation: how many samples apart its taps are, so that the
    /// head reaches back `(head_kernel_size - 1) * head_dilation` samples. It is
    /// the `head_dilation` key of the file's nested `head` block, as NAM Core
    /// v0.6.0 reads it, and `1` when the key is absent or the array has no such
    /// block (the A1 `head_size` / `head_bias` form). A parsed config never holds
    /// `0`: the parser refuses it.
    pub head_dilation: usize,
    /// Whether the head rechannel has a bias.
    pub head_bias: bool,
    /// Residual 1×1 config.
    pub layer1x1: Layer1x1Config,
    /// Head 1×1 config.
    pub head1x1: Head1x1Config,
    /// FiLM: applied to the layer input before the dilated conv.
    pub conv_pre_film: FilmConfig,
    /// FiLM: applied to the dilated-conv output.
    pub conv_post_film: FilmConfig,
    /// FiLM: applied to the conditioning before the input mixer.
    pub input_mixin_pre_film: FilmConfig,
    /// FiLM: applied to the input-mixer output.
    pub input_mixin_post_film: FilmConfig,
    /// FiLM: applied to the conv+mixin sum before activation.
    pub activation_pre_film: FilmConfig,
    /// FiLM: applied to the activation output.
    pub activation_post_film: FilmConfig,
    /// FiLM: applied to the layer1x1 output, under every gating mode.
    pub layer1x1_post_film: FilmConfig,
    /// FiLM: applied to the head1x1 output.
    pub head1x1_post_film: FilmConfig,
}

impl LayerArrayConfig {
    /// The array's uniform gating mode.
    ///
    /// `normalize()` produces one `gating_modes` entry per layer, and the runtime
    /// guards that they are all equal before building (mixed modes are an
    /// `UnsupportedFeature`). This accessor encapsulates that post-guard invariant
    /// — the single uniform mode — instead of indexing `gating_modes[0]` at each use
    /// site (which would panic on a config whose `gating_modes` a caller has emptied,
    /// since the field is `pub`). Returns [`GatingMode::None`] for an empty list.
    pub fn gating_mode(&self) -> GatingMode {
        self.gating_modes
            .first()
            .copied()
            .unwrap_or(GatingMode::None)
    }
}

/// On-disk shape of a layer-array config: optional / either-or fields exactly as
/// NAM writes them. Converted to [`LayerArrayConfig`] by [`Self::normalize`].
#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct RawLayerArrayConfig {
    input_size: usize,
    condition_size: usize,
    channels: usize,
    #[serde(default)]
    bottleneck: Option<usize>,
    dilations: Vec<usize>,
    #[serde(default)]
    kernel_size: Option<usize>,
    #[serde(default)]
    kernel_sizes: Option<Vec<usize>>,
    activation: serde_json::Value,
    #[serde(default)]
    gating_mode: Option<serde_json::Value>,
    #[serde(default)]
    gated: Option<bool>,
    /// `None` only when the key is absent: a `null` is kept as a value, since NAM
    /// Core tells the two apart on a gated layer.
    #[serde(default, deserialize_with = "present_value")]
    secondary_activation: Option<serde_json::Value>,
    #[serde(default)]
    groups_input: Option<usize>,
    #[serde(default)]
    groups_input_mixin: Option<usize>,
    #[serde(default)]
    head: Option<serde_json::Value>,
    #[serde(default)]
    head_size: Option<usize>,
    #[serde(default)]
    head_bias: Option<bool>,
    #[serde(default)]
    layer1x1: Option<serde_json::Value>,
    #[serde(default)]
    head1x1: Option<serde_json::Value>,
    #[serde(default)]
    conv_pre_film: Option<serde_json::Value>,
    #[serde(default)]
    conv_post_film: Option<serde_json::Value>,
    #[serde(default)]
    input_mixin_pre_film: Option<serde_json::Value>,
    #[serde(default)]
    input_mixin_post_film: Option<serde_json::Value>,
    #[serde(default)]
    activation_pre_film: Option<serde_json::Value>,
    #[serde(default)]
    activation_post_film: Option<serde_json::Value>,
    #[serde(default)]
    layer1x1_post_film: Option<serde_json::Value>,
    #[serde(default)]
    head1x1_post_film: Option<serde_json::Value>,
}

impl RawLayerArrayConfig {
    pub(crate) fn normalize(self) -> Result<LayerArrayConfig, String> {
        let n = self.dilations.len();
        if n == 0 {
            return Err("layer-array has no dilations".into());
        }

        let kernel_sizes = match (self.kernel_size, self.kernel_sizes) {
            (Some(_), Some(_)) => {
                return Err("layer-array specifies both kernel_size and kernel_sizes".into())
            }
            (Some(k), None) => vec![k; n],
            (None, Some(ks)) => {
                if ks.len() != n {
                    return Err(format!(
                        "kernel_sizes length {} != number of layers {n}",
                        ks.len()
                    ));
                }
                ks
            }
            (None, None) => {
                return Err("layer-array specifies neither kernel_size nor kernel_sizes".into())
            }
        };

        let activations = broadcast_activations(&self.activation, n)?;

        // `gating_mode` (A2, per-layer enum) supersedes the legacy boolean `gated`
        // (A1) when both are present: the richer field wins silently. In practice a
        // file carries one or the other, so the conflict is theoretical.
        let gating_modes = match (&self.gating_mode, self.gated) {
            (Some(v), _) => broadcast_gating(v, n)?,
            (None, Some(true)) => vec![GatingMode::Gated; n],
            (None, _) => vec![GatingMode::None; n],
        };

        let secondary_activations = match &self.gating_mode {
            Some(gating_mode) => gate_activations(
                gating_mode.is_array(),
                &gating_modes,
                self.secondary_activation.as_ref(),
            )?,
            // With the older `gated` key, or neither key, NAM Core never reads
            // `secondary_activation`: a gate is a Sigmoid whatever the file holds.
            None => vec![default_sigmoid(); n],
        };

        let (head_size, head_kernel_size, head_dilation, head_bias) = match &self.head {
            Some(h) if !h.is_null() => {
                let out = h
                    .get("out_channels")
                    .and_then(|x| x.as_u64())
                    .ok_or("layer head missing out_channels")? as usize;
                let k = h
                    .get("kernel_size")
                    .and_then(|x| x.as_u64())
                    .ok_or("layer head missing kernel_size")? as usize;
                // NAMCore requires `bias` on a nested head object (`.at("bias")`
                // throws if absent). We're leniently defaulting to `true` — the value
                // every real exporter writes — so a hand-edited file missing it still
                // loads with the NAMCore-default behavior rather than erroring.
                let bias = h.get("bias").and_then(|x| x.as_bool()).unwrap_or(true);
                // Optional, and 1 when absent, as in NAM Core v0.6.0
                // (`wavenet/model.cpp`). A key that is there has to hold a count of
                // samples: NAM Core throws on a null or a string, and this errors.
                let dilation = match h.get("head_dilation") {
                    None => 1,
                    Some(d) => d
                        .as_u64()
                        .and_then(|d| usize::try_from(d).ok())
                        .ok_or("layer-array head_dilation must be a positive integer")?,
                };
                (out, k, dilation, bias)
            }
            _ => {
                let hs = self
                    .head_size
                    .ok_or("layer-array missing head_size (and no head object)")?;
                (hs, 1, 1, self.head_bias.unwrap_or(false))
            }
        };

        // Reject zero/degenerate dimensions before they reach the runtime: a
        // `head_kernel_size == 0` underflows `head_kernel_size - 1` and overflows
        // the `Conv1d` ring buffer; zero kernel/dilation/channel counts likewise
        // produce nonsense buffers. NAMCore rejects `head_kernel_size < 1`
        // (`wavenet/model.cpp`); mirror that here as a clean `Err`, not a panic.
        if head_kernel_size == 0 {
            return Err("layer-array head_kernel_size must be >= 1".into());
        }
        // NAM Core does not check `head_dilation`. It runs a 0, with every tap of the
        // head reading the current sample, and it reads outside its buffer on a
        // negative one. Neither is a head any exporter writes, so a 0 is refused
        // here, as a 0 in `dilations` is below. (A negative one never parses.)
        if head_dilation == 0 {
            return Err("layer-array head_dilation must be a positive integer".into());
        }
        if self.channels == 0 {
            return Err("layer-array channels must be >= 1".into());
        }
        if head_size == 0 {
            return Err("layer-array head_size must be >= 1".into());
        }
        if kernel_sizes.contains(&0) {
            return Err("layer-array kernel_sizes entries must be >= 1".into());
        }
        if self.dilations.contains(&0) {
            return Err("layer-array dilations entries must be >= 1".into());
        }
        let bottleneck = self.bottleneck.unwrap_or(self.channels);
        if bottleneck == 0 {
            return Err("layer-array bottleneck must be >= 1".into());
        }

        let groups_input = self.groups_input.unwrap_or(1);
        let groups_input_mixin = self.groups_input_mixin.unwrap_or(1);
        let layer1x1 = Layer1x1Config::from_json(self.layer1x1.as_ref());
        let head1x1 = Head1x1Config::from_json(self.head1x1.as_ref());
        let films = [
            FilmConfig::from_json(self.conv_pre_film.as_ref()),
            FilmConfig::from_json(self.conv_post_film.as_ref()),
            FilmConfig::from_json(self.input_mixin_pre_film.as_ref()),
            FilmConfig::from_json(self.input_mixin_post_film.as_ref()),
            FilmConfig::from_json(self.activation_pre_film.as_ref()),
            FilmConfig::from_json(self.activation_post_film.as_ref()),
            FilmConfig::from_json(self.layer1x1_post_film.as_ref()),
            FilmConfig::from_json(self.head1x1_post_film.as_ref()),
        ];
        // Grouped-conv group counts must be >= 1: a zero divides by zero when the
        // runtime lays out the block-diagonal weight tensor. (Divisibility of the
        // channel dims by the group count is checked in `array_weight_count`, which
        // knows every dim.) Reject here as a clean `Err`, not a panic — mirroring
        // NAMCore's `% groups` precondition.
        let group_counts = [
            ("groups_input", groups_input),
            ("groups_input_mixin", groups_input_mixin),
            ("layer1x1.groups", layer1x1.groups),
            ("head1x1.groups", head1x1.groups),
            (
                "film.groups",
                films.iter().map(|f| f.groups).min().unwrap_or(1),
            ),
        ];
        for (name, g) in group_counts {
            if g == 0 {
                return Err(format!("layer-array {name} must be >= 1"));
            }
        }
        let [conv_pre_film, conv_post_film, input_mixin_pre_film, input_mixin_post_film, activation_pre_film, activation_post_film, layer1x1_post_film, head1x1_post_film] =
            films;

        Ok(LayerArrayConfig {
            input_size: self.input_size,
            condition_size: self.condition_size,
            channels: self.channels,
            bottleneck,
            dilations: self.dilations,
            kernel_sizes,
            activations,
            gating_modes,
            secondary_activations,
            groups_input,
            groups_input_mixin,
            head_size,
            head_kernel_size,
            head_dilation,
            head_bias,
            layer1x1,
            head1x1,
            conv_pre_film,
            conv_post_film,
            input_mixin_pre_film,
            input_mixin_post_film,
            activation_pre_film,
            activation_post_film,
            layer1x1_post_film,
            head1x1_post_film,
        })
    }
}

/// Deserializes a key that is present as `Some`, a JSON `null` included. With
/// `#[serde(default)]` an absent key stays `None`.
fn present_value<'de, D>(deserializer: D) -> Result<Option<serde_json::Value>, D::Error>
where
    D: Deserializer<'de>,
{
    serde_json::Value::deserialize(deserializer).map(Some)
}

/// A `Named{"Sigmoid"}` activation, the gating secondary default.
fn default_sigmoid() -> ActivationSpec {
    ActivationSpec::Named {
        name: "Sigmoid".into(),
        negative_slope: None,
    }
}

/// Broadcast a single activation or expand a per-layer list to length `n`.
/// Expand a per-layer field to length `n`: a JSON array must already be exactly
/// `n` long (each element parsed by `parse`); any other (scalar) value is parsed
/// once and broadcast to all `n` layers. `kind` names the field in length errors.
fn broadcast<T: Clone>(
    v: &serde_json::Value,
    n: usize,
    kind: &str,
    parse: impl Fn(&serde_json::Value) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    match v {
        serde_json::Value::Array(items) => {
            if items.len() != n {
                return Err(format!(
                    "{kind} list length {} != number of layers {n}",
                    items.len()
                ));
            }
            items.iter().map(&parse).collect()
        }
        other => Ok(vec![parse(other)?; n]),
    }
}

fn parse_activation(e: &serde_json::Value) -> Result<ActivationSpec, String> {
    serde_json::from_value::<ActivationSpec>(e.clone()).map_err(|e| e.to_string())
}

fn broadcast_activations(v: &serde_json::Value, n: usize) -> Result<Vec<ActivationSpec>, String> {
    broadcast(v, n, "activation", parse_activation)
}

/// The gate activation of each layer of an array that has a `gating_mode`, read
/// from `secondary_activation` the way NAM Core reads it (`NAM/wavenet/model.cpp`,
/// v0.6.0). `modes` is the parsed `gating_mode`, one per layer, and
/// `gating_mode_is_list` says whether the file wrote it as a list.
///
/// - A layer with no gate does not read the key. It gets the Sigmoid default, which
///   is never run, so whatever the file holds there loads.
/// - A GATED or BLENDED layer reads it: its own element when both keys are lists,
///   and otherwise the whole value, which then has to be one activation. No key
///   means Sigmoid. A `null`, a number, or a list where one activation is wanted
///   comes back as [`ActivationSpec::Unsupported`], which building a model refuses,
///   as NAM Core refuses the file.
/// - A list is held to the number of layers only when `gating_mode` is a list too,
///   and then whether or not any layer is gated.
fn gate_activations(
    gating_mode_is_list: bool,
    modes: &[GatingMode],
    secondary: Option<&serde_json::Value>,
) -> Result<Vec<ActivationSpec>, String> {
    let per_layer = match secondary {
        Some(serde_json::Value::Array(items)) if gating_mode_is_list => {
            if items.len() != modes.len() {
                return Err(format!(
                    "secondary_activation list length {} != number of layers {}",
                    items.len(),
                    modes.len()
                ));
            }
            Some(items)
        }
        _ => None,
    };
    modes
        .iter()
        .enumerate()
        .map(|(i, mode)| match (mode, secondary, per_layer) {
            (GatingMode::None, _, _) | (_, None, _) => Ok(default_sigmoid()),
            (_, _, Some(items)) => parse_activation(&items[i]),
            (_, Some(whole), None) => parse_activation(whole),
        })
        .collect()
}

/// Broadcast a single gating name or expand a per-layer list to length `n`.
fn broadcast_gating(v: &serde_json::Value, n: usize) -> Result<Vec<GatingMode>, String> {
    broadcast(v, n, "gating_mode", |e| {
        e.as_str()
            .ok_or_else(|| "gating_mode entry is not a string".to_string())
            .and_then(GatingMode::from_name)
    })
}

#[cfg(test)]
mod layer_array_normalize_tests {
    use super::*;

    fn norm(v: serde_json::Value) -> LayerArrayConfig {
        let raw: RawLayerArrayConfig = serde_json::from_value(v).unwrap();
        raw.normalize().unwrap()
    }

    #[test]
    fn a1_layer_broadcasts_scalar_kernel_and_string_activation() {
        let la = norm(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 2, "head_size": 1,
            "kernel_size": 3, "dilations": [1, 2, 4], "activation": "Tanh",
            "gated": false, "head_bias": false
        }));
        assert_eq!(la.channels, 2);
        assert_eq!(la.bottleneck, 2);
        assert_eq!(la.kernel_sizes, vec![3, 3, 3]);
        assert_eq!(la.gating_modes, vec![GatingMode::None; 3]);
        assert_eq!(la.head_size, 1);
        assert_eq!(la.head_kernel_size, 1);
        assert_eq!(la.head_dilation, 1);
        assert!(!la.head_bias);
        assert!(la.layer1x1.active);
        assert!(!la.head1x1.active);
        assert_eq!(la.groups_input, 1);
        assert_eq!(la.activations.len(), 3);
        assert!(matches!(&la.activations[0], ActivationSpec::Named { name, .. } if name == "Tanh"));
        let g = norm(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 2, "head_size": 1,
            "kernel_size": 3, "dilations": [1], "activation": "Tanh",
            "gated": true, "head_bias": true
        }));
        assert_eq!(g.gating_modes, vec![GatingMode::Gated]);
    }

    #[test]
    fn a2_flexible_layer_parses_per_layer_vectors_and_nested_head() {
        let la = norm(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 3, "bottleneck": 3,
            "dilations": [1, 3, 7],
            "kernel_sizes": [6, 6, 15],
            "activation": [
                {"type": "LeakyReLU", "negative_slope": 0.01},
                {"type": "LeakyReLU", "negative_slope": 0.01},
                {"type": "LeakyReLU", "negative_slope": 0.01}
            ],
            "head": {"out_channels": 1, "kernel_size": 16, "bias": true},
            "head1x1": {"active": false, "out_channels": 1, "groups": 1},
            "layer1x1": {"active": true, "groups": 1},
            "groups_input": 1, "groups_input_mixin": 1,
            "gating_mode": ["none", "none", "none"],
            "secondary_activation": [null, null, null],
            "conv_pre_film": {"active": false, "shift": true, "groups": 1}
        }));
        assert_eq!(la.kernel_sizes, vec![6, 6, 15]);
        assert_eq!(la.gating_modes, vec![GatingMode::None; 3]);
        assert_eq!(la.head_size, 1);
        assert_eq!(la.head_kernel_size, 16);
        assert_eq!(la.head_dilation, 1);
        assert!(la.head_bias);
        assert_eq!(la.bottleneck, 3);
        assert_eq!(la.activations.len(), 3);
        assert!(!la.conv_pre_film.active);
    }

    /// A two-layer array with the given gating keys and `secondary_activation`.
    fn gate_layer(extra: serde_json::Value) -> Result<LayerArrayConfig, String> {
        let mut layer = serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 2, "head_size": 1,
            "kernel_size": 3, "dilations": [1, 2], "activation": "Tanh",
            "head_bias": false
        });
        for (key, value) in extra.as_object().expect("an object of extra keys") {
            layer[key.as_str()] = value.clone();
        }
        let raw: RawLayerArrayConfig = serde_json::from_value(layer).unwrap();
        raw.normalize()
    }

    fn named(name: &str) -> ActivationSpec {
        ActivationSpec::Named {
            name: name.into(),
            negative_slope: None,
        }
    }

    /// NAM Core reads `secondary_activation` only for a layer that `gating_mode`
    /// gates (`tests/secondary_activation.rs` holds the whole table against the
    /// oracle). Everywhere else the parsed value is the Sigmoid default, whatever
    /// the file holds.
    #[test]
    fn secondary_activation_is_not_read_where_nam_core_does_not_read_it() {
        let sigmoids = vec![named("Sigmoid"); 2];
        for junk in [
            serde_json::json!(""),
            serde_json::json!("NotAnActivation"),
            serde_json::json!(5),
            serde_json::json!(null),
            serde_json::json!(["", ""]),
            serde_json::json!(["Tanh"]),
        ] {
            for gating in [
                serde_json::json!({"gating_mode": "none"}),
                serde_json::json!({}),
                serde_json::json!({"gated": false}),
                serde_json::json!({"gated": true}),
            ] {
                let mut keys = gating.clone();
                keys["secondary_activation"] = junk.clone();
                let la = gate_layer(keys).unwrap_or_else(|e| panic!("{gating} {junk}: {e}"));
                assert_eq!(la.secondary_activations, sigmoids, "{gating} {junk}");
            }
        }
        // A list of ungated layers does not read the values either, but there a
        // list of the wrong length is an error, as in NAM Core.
        let la = gate_layer(serde_json::json!({
            "gating_mode": ["none", "none"], "secondary_activation": ["", 5]
        }))
        .unwrap();
        assert_eq!(la.secondary_activations, sigmoids);
        let err = gate_layer(serde_json::json!({
            "gating_mode": ["none", "none"], "secondary_activation": ["Tanh"]
        }))
        .unwrap_err();
        assert!(err.contains("secondary_activation list length 1"), "{err}");
    }

    #[test]
    fn secondary_activation_is_read_for_a_gated_layer() {
        let gate = |keys: serde_json::Value| gate_layer(keys).unwrap().secondary_activations;

        // No key: Sigmoid.
        assert_eq!(
            gate(serde_json::json!({"gating_mode": "gated"})),
            vec![named("Sigmoid"); 2]
        );
        // One activation serves every gated layer, under either form of gating_mode.
        for gating_mode in [
            serde_json::json!("blended"),
            serde_json::json!(["gated", "gated"]),
        ] {
            assert_eq!(
                gate(serde_json::json!({
                    "gating_mode": gating_mode, "secondary_activation": {"type": "Tanh"}
                })),
                vec![named("Tanh"); 2]
            );
        }
        // Two lists pair up layer by layer.
        assert_eq!(
            gate(serde_json::json!({
                "gating_mode": ["gated", "gated"], "secondary_activation": ["Tanh", "ReLU"]
            })),
            vec![named("Tanh"), named("ReLU")]
        );
        // What NAM Core cannot read as one activation is kept as `Unsupported`,
        // which building a model refuses: a null, and a list under a single mode.
        assert_eq!(
            gate(serde_json::json!({
                "gating_mode": ["gated", "gated"], "secondary_activation": [null, "Tanh"]
            })),
            vec![
                ActivationSpec::Unsupported(serde_json::Value::Null),
                named("Tanh")
            ]
        );
        assert_eq!(
            gate(serde_json::json!({"gating_mode": "gated", "secondary_activation": null})),
            vec![ActivationSpec::Unsupported(serde_json::Value::Null); 2]
        );
        let list = serde_json::json!(["Tanh", "Tanh"]);
        assert_eq!(
            gate(serde_json::json!({"gating_mode": "gated", "secondary_activation": list})),
            vec![ActivationSpec::Unsupported(list.clone()); 2]
        );
    }

    /// The two nested-head configs of NAM Core's own parser test
    /// (`tools/test/test_wavenet/test_layer_head_config.cpp`, v0.6.0), which asserts
    /// `head_dilation == 1` for the first and `== 3` for the second.
    #[test]
    fn nested_head_dilation_is_parsed_and_defaults_to_one() {
        let nested_head = |head: serde_json::Value| {
            norm(serde_json::json!({
                "input_size": 1, "condition_size": 1, "head": head, "channels": 2,
                "kernel_size": 1, "dilations": [1], "activation": "ReLU"
            }))
        };

        let absent = nested_head(serde_json::json!({
            "out_channels": 1, "kernel_size": 3, "bias": true
        }));
        assert_eq!(absent.head_kernel_size, 3);
        assert_eq!(absent.head_dilation, 1);

        let three = nested_head(serde_json::json!({
            "out_channels": 1, "kernel_size": 3, "head_dilation": 3, "bias": true
        }));
        assert_eq!(three.head_size, 1);
        assert_eq!(three.head_kernel_size, 3);
        assert_eq!(three.head_dilation, 3);
        assert!(three.head_bias);
    }

    #[test]
    fn both_kernel_forms_is_an_error() {
        let raw: RawLayerArrayConfig = serde_json::from_value(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
            "kernel_size": 3, "kernel_sizes": [3], "dilations": [1],
            "activation": "Tanh", "gated": false, "head_bias": false
        }))
        .unwrap();
        assert!(raw.normalize().is_err());
    }

    #[test]
    fn kernel_sizes_length_mismatch_is_an_error() {
        let raw: RawLayerArrayConfig = serde_json::from_value(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
            "kernel_sizes": [3, 3], "dilations": [1],
            "activation": "Tanh", "gated": false, "head_bias": false
        }))
        .unwrap();
        assert!(raw.normalize().is_err());
    }

    #[test]
    fn activation_list_length_mismatch_is_an_error() {
        let raw: RawLayerArrayConfig = serde_json::from_value(serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
            "kernel_size": 3, "dilations": [1, 2],
            "activation": ["Tanh"], "gated": false, "head_bias": false
        }))
        .unwrap();
        assert!(raw.normalize().is_err());
    }

    /// Build a minimal-but-valid raw layer-array, then apply `mutate` so each
    /// degenerate-dimension test only has to express the one field it breaks.
    fn raw_layer_array(mutate: impl FnOnce(&mut serde_json::Value)) -> RawLayerArrayConfig {
        let mut v = serde_json::json!({
            "input_size": 1, "condition_size": 1, "channels": 1, "head_size": 1,
            "kernel_size": 3, "dilations": [1],
            "activation": "Tanh", "gated": false, "head_bias": false
        });
        mutate(&mut v);
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn baseline_raw_layer_array_normalizes() {
        // Guard: the helper's unmutated form must be valid, else the negative
        // tests below would pass for the wrong reason.
        assert!(raw_layer_array(|_| {}).normalize().is_ok());
    }

    #[test]
    fn zero_channels_is_an_error() {
        let raw = raw_layer_array(|v| v["channels"] = serde_json::json!(0));
        assert!(raw.normalize().is_err());
    }

    #[test]
    fn zero_head_size_is_an_error() {
        let raw = raw_layer_array(|v| v["head_size"] = serde_json::json!(0));
        assert!(raw.normalize().is_err());
    }

    #[test]
    fn zero_kernel_size_is_an_error() {
        let raw = raw_layer_array(|v| v["kernel_size"] = serde_json::json!(0));
        assert!(raw.normalize().is_err());
    }

    #[test]
    fn zero_dilation_is_an_error() {
        let raw = raw_layer_array(|v| v["dilations"] = serde_json::json!([0]));
        assert!(raw.normalize().is_err());
    }

    #[test]
    fn zero_bottleneck_is_an_error() {
        // An explicit `bottleneck == 0` yields `mid == 0` and degenerate conv buffers;
        // reject it like the other zero dims (it is otherwise unguarded since it
        // defaults to `channels` when absent).
        let raw = raw_layer_array(|v| v["bottleneck"] = serde_json::json!(0));
        assert!(raw.normalize().is_err());
    }

    #[test]
    fn zero_groups_is_an_error() {
        // `groups == 0` would divide-by-zero in the block-diagonal weight layout.
        for field in ["groups_input", "groups_input_mixin"] {
            let raw = raw_layer_array(|v| v[field] = serde_json::json!(0));
            assert!(raw.normalize().is_err(), "{field} == 0 must error");
        }
        let raw = raw_layer_array(|v| {
            v["layer1x1"] = serde_json::json!({ "active": true, "groups": 0 });
        });
        assert!(raw.normalize().is_err(), "layer1x1.groups == 0 must error");
    }

    #[test]
    fn zero_head_kernel_size_is_an_error() {
        let raw = raw_layer_array(|v| {
            v.as_object_mut().unwrap().remove("head_size");
            v["head"] = serde_json::json!({
                "out_channels": 1, "kernel_size": 0, "activation": "ReLU"
            });
        });
        assert!(raw.normalize().is_err());
    }

    /// The baseline array with a nested 3-tap head carrying `head_dilation`.
    fn raw_with_head_dilation(head_dilation: serde_json::Value) -> RawLayerArrayConfig {
        raw_layer_array(|v| {
            v.as_object_mut().unwrap().remove("head_size");
            v["head"] = serde_json::json!({
                "out_channels": 1, "kernel_size": 3, "head_dilation": head_dilation,
                "bias": false
            });
        })
    }

    #[test]
    fn head_dilation_that_is_not_a_positive_integer_is_an_error() {
        use serde_json::json;
        // Guard: the helper's form is valid for a value that should pass.
        let ok = raw_with_head_dilation(json!(2)).normalize().unwrap();
        assert_eq!(ok.head_dilation, 2);

        for bad in [json!(0), json!(-1), json!(1.5), json!(null), json!("3")] {
            let raw = raw_with_head_dilation(bad.clone());
            assert!(raw.normalize().is_err(), "head_dilation {bad} must error");
        }
    }
}

#[cfg(test)]
mod a2_subconfig_tests {
    use super::*;

    #[test]
    fn gating_mode_from_str() {
        assert_eq!(GatingMode::from_name("none").unwrap(), GatingMode::None);
        assert_eq!(GatingMode::from_name("gated").unwrap(), GatingMode::Gated);
        assert_eq!(
            GatingMode::from_name("blended").unwrap(),
            GatingMode::Blended
        );
        assert!(GatingMode::from_name("wat").is_err());
    }

    #[test]
    fn film_absent_or_false_is_inactive() {
        assert_eq!(FilmConfig::from_json(None), FilmConfig::INACTIVE);
        assert_eq!(
            FilmConfig::from_json(Some(&serde_json::json!(false))),
            FilmConfig::INACTIVE
        );
    }

    #[test]
    fn film_object_defaults_active_shift_groups() {
        let v = serde_json::json!({});
        let f = FilmConfig::from_json(Some(&v));
        assert_eq!(
            f,
            FilmConfig {
                active: true,
                shift: true,
                groups: 1
            }
        );
        let v = serde_json::json!({"active": false, "shift": false, "groups": 2});
        assert_eq!(
            FilmConfig::from_json(Some(&v)),
            FilmConfig {
                active: false,
                shift: false,
                groups: 2
            }
        );
    }

    #[test]
    fn layer1x1_defaults_active_true_groups_1() {
        assert_eq!(
            Layer1x1Config::from_json(None),
            Layer1x1Config {
                active: true,
                groups: 1
            }
        );
        let v = serde_json::json!({"active": true, "groups": 1});
        assert_eq!(
            Layer1x1Config::from_json(Some(&v)),
            Layer1x1Config {
                active: true,
                groups: 1
            }
        );
    }

    #[test]
    fn head1x1_defaults_inactive() {
        let h = Head1x1Config::from_json(None);
        assert_eq!(
            h,
            Head1x1Config {
                active: false,
                out_channels: None,
                groups: 1
            }
        );
        let v = serde_json::json!({"active": false, "out_channels": 1, "groups": 1});
        assert_eq!(
            Head1x1Config::from_json(Some(&v)),
            Head1x1Config {
                active: false,
                out_channels: Some(1),
                groups: 1
            }
        );
    }
}

#[cfg(test)]
mod wavenet_config_tests {
    use super::*;

    fn parse(json: &str) -> WaveNetConfig {
        match NamModel::from_json_str(json).unwrap().config {
            ModelConfig::WaveNet(c) => c,
            other => panic!("expected WaveNet, got {other:?}"),
        }
    }

    #[test]
    fn a1_config_parses_unchanged() {
        let c = parse(
            r#"{
            "version":"0.5.4","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":2,"head_size":1,
                    "kernel_size":3,"dilations":[1,2],"activation":"Tanh",
                    "gated":false,"head_bias":false}],
                "head":null,"head_scale":2.0},
            "weights":[]}"#,
        );
        assert_eq!(c.layers.len(), 1);
        assert_eq!(c.head_scale, 2.0);
        assert!(c.post_stack_head.is_none());
        assert!(c.condition_dsp.is_none());
        assert_eq!(c.layers[0].kernel_sizes, vec![3, 3]);
    }

    #[test]
    fn a2_flexible_container_submodel_config_parses() {
        let c = parse(
            r#"{
            "version":"0.7.0","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":3,"bottleneck":3,
                    "dilations":[1,3,7],"kernel_sizes":[6,6,15],
                    "activation":[{"type":"LeakyReLU"},{"type":"LeakyReLU"},{"type":"LeakyReLU"}],
                    "head":{"out_channels":1,"kernel_size":16,"bias":true},
                    "head1x1":{"active":false},"layer1x1":{"active":true,"groups":1},
                    "gating_mode":["none","none","none"]}],
                "head":null,"head_scale":0.5},
            "weights":[]}"#,
        );
        assert_eq!(c.layers[0].head_kernel_size, 16);
        assert_eq!(c.layers[0].kernel_sizes, vec![6, 6, 15]);
        assert!(c.post_stack_head.is_none());
    }

    #[test]
    fn post_stack_head_parses() {
        let c = parse(
            r#"{
            "version":"0.6.0","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":2,"head_size":2,
                    "kernel_size":3,"dilations":[1],"activation":"Tanh",
                    "gated":false,"head_bias":false}],
                "head":{"channels":4,"out_channels":1,"kernel_sizes":[1,1],"activation":"ReLU"},
                "head_scale":1.0},
            "weights":[]}"#,
        );
        let h = c.post_stack_head.expect("post-stack head present");
        assert_eq!(h.channels, 4);
        assert_eq!(h.out_channels, 1);
        assert_eq!(h.kernel_sizes, vec![1, 1]);
    }

    #[test]
    fn condition_dsp_parses_as_nested_model() {
        let c = parse(
            r#"{
            "version":"0.6.0","architecture":"WaveNet","config":{
                "layers":[{"input_size":1,"condition_size":1,"channels":2,"head_size":1,
                    "kernel_size":3,"dilations":[1],"activation":"Tanh",
                    "gated":false,"head_bias":false}],
                "head":null,"head_scale":1.0,
                "condition_dsp":{"version":"0.5.4","architecture":"WaveNet","config":{
                    "layers":[{"input_size":1,"condition_size":1,"channels":1,"head_size":1,
                        "kernel_size":1,"dilations":[1],"activation":"Tanh",
                        "gated":false,"head_bias":false}],
                    "head":null,"head_scale":1.0},"weights":[]}},
            "weights":[]}"#,
        );
        let dsp = c.condition_dsp.expect("condition_dsp present");
        assert_eq!(dsp.architecture, "WaveNet");
    }
}
