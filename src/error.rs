use thiserror::Error;

/// Errors produced when loading or building a NAM model.
///
/// `#[non_exhaustive]` so a new error doesn't break downstream `match`es: give a
/// `match` on it a wildcard arm.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// The `.nam` JSON could not be parsed.
    #[error("failed to parse .nam JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// The source could not be read: the file given to
    /// [`NamModel::from_file`](crate::NamModel::from_file) is missing, unreadable
    /// or not UTF-8 text, or the reader given to
    /// [`NamModel::from_reader`](crate::NamModel::from_reader) failed. Carries the
    /// underlying [`std::io::Error`].
    #[error("failed to read .nam data: {0}")]
    Io(#[from] std::io::Error),

    /// The `.nam` file declares a format version the loaders do not accept. Carries
    /// the `version` string as the file has it.
    ///
    /// The accepted versions are the ones NAM Core loads: `0.5.0` up to any `0.7.x`.
    /// An older file, one of a newer minor or major version, and one whose `version`
    /// string is not three dot-separated numbers are all refused, and before the `config`
    /// is read, so a file of another version is reported as that and not as a
    /// [`Json`](Self::Json) error about a field it lacks.
    ///
    /// A nested model, a `condition_dsp`, a container's submodel or a Sequential's
    /// child, carries a version of its own and is held to the same range, so the
    /// string may be that one and not the file's. See "File versions" in the
    /// crate-level docs.
    #[error("unsupported .nam file version {0:?}: supported versions are 0.5.0 up to 0.7.x")]
    UnsupportedVersion(String),

    /// The model's `architecture` field is not one this crate can run.
    #[error("unsupported model architecture: {0:?}")]
    UnsupportedArchitecture(String),

    /// An `activation` field names a function this crate does not implement. The
    /// crate doc's "A2 feature support" section lists the ones it does.
    #[error("unsupported activation function: {0:?}")]
    UnsupportedActivation(String),

    /// A `.nam` config uses a feature this crate does not yet implement (e.g.
    /// multi-channel input, a post-stack head with more than one output channel,
    /// mixed gating modes within one layer array, an empty container, or a
    /// Sequential as a `condition_dsp`), or its parts do not fit together (e.g. a
    /// layer array whose `input_size` is not the channel count of the array before
    /// it, a convolution with no channels, or a Sequential whose children state
    /// different sample rates).
    /// Rejected explicitly rather than silently mis-run — see the crate-level
    /// docs for the full list of supported and rejected features.
    #[error("unsupported model feature: {0}")]
    UnsupportedFeature(String),

    /// The flat `weights` array did not contain the number of values the
    /// `config` implies (corrupt file, or a config/weights mismatch). A Sequential
    /// implies none: its children carry their own.
    #[error("weight count mismatch: config implies {expected} weights, file has {found}")]
    // Deliberately not `#[non_exhaustive]`, unlike the rest of the parsed surface:
    // the two counts are the whole error, so a pattern on it need not end in `..`.
    WeightCountMismatch {
        /// Number of weights the `config` implies the file must contain.
        expected: usize,
        /// Number of weights actually present in the file's flat `weights` array.
        found: usize,
    },

    /// The `config` describes a model too large to build. Indicates a corrupt or
    /// adversarial file rather than a real capture. It is returned when any of these
    /// holds:
    ///
    /// - The declared dimensions imply a weight count that overflows `usize`.
    /// - A WaveNet's prewarm length
    ///   ([`Model::prewarm_samples`](crate::Model::prewarm_samples)) is more than
    ///   `2^20` samples, about 22 seconds at 48 kHz. That is the WaveNet's receptive
    ///   field, with the receptive field of a nested `condition_dsp` counted in. The
    ///   one case where it is longer is an LSTM among the nested models: an LSTM has
    ///   no receptive field but prewarms for half a second (24,000 samples at
    ///   48 kHz), and that counts too. Such a model is refused at a receptive field
    ///   that much below `2^20`. A nested Linear is the opposite, taps that count as
    ///   receptive field and take no prewarming, and there the receptive field is
    ///   what is held to `2^20`. Loading keeps a receptive field of history per
    ///   channel and runs the model over the prewarm length.
    /// - The convolution history of all the file's WaveNets together, every
    ///   submodel, nested `condition_dsp` and child of a Sequential included, is
    ///   more than `2^26` values (256 MiB).
    /// - A Sequential's prewarm length
    ///   ([`Model::prewarm_samples`](crate::Model::prewarm_samples)) is more than
    ///   `2^20` samples: what its children need for their own state, plus its
    ///   receptive field. Loading runs the whole chain over that many samples, so
    ///   children that are each within their own limits can still add up to too
    ///   much: three LSTMs at 768 kHz, or impulse responses of more than a million
    ///   taps between them.
    ///
    /// The model that is too large is never built: each check runs before that model
    /// allocates anything. What the loader had already built by then, a nested
    /// `condition_dsp` or the submodels that come before it in a container, passed
    /// the same checks, so it is within the same ceilings; it is dropped with the
    /// error. (The children of a Sequential that would take too long to settle are
    /// the one case built first: the length is only known once they are. Each passed
    /// its own checks, and the chain is never run.)
    ///
    /// Real models are orders of magnitude below both ceilings: NAM's standard
    /// WaveNet has a receptive field of 4093 samples and keeps about 0.3 million
    /// values of history.
    #[error("model config dimensions are too large to be valid")]
    ConfigTooLarge,
}
