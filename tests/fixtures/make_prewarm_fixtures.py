#!/usr/bin/env python3
"""Generate the prewarm fixtures, oracled by NAMCore.

These are the reference for prewarming: `Model::from_nam` and `Model::reset` return a
settled model, `Model::prewarm_samples` says how long settling takes, and
`Model::from_nam_without_prewarm` opts out.

* `prewarm_samples.json` — NAMCore's `GetPrewarmSamples()` for every fixture model
  nam-rs builds, keyed by file name. A `SlimmableContainer` also gets one entry per
  submodel, keyed `<file>#<index>`, taken from that submodel oracled on its own (the
  container's own entry is its default, i.e. last, submodel).
* `expected_lstm_prewarmed.json` / `expected_lstm_standard_prewarmed.json` — the LSTM
  fixtures run through the oracle's default (prewarmed) mode on their existing inputs.
  The other LSTM expectations come from torch, which does not prewarm.
* `lstm_unsettled.nam` + `expected_lstm_unsettled_prewarmed.json` — `reference_lstm.nam`
  with its exported initial hidden/cell state overwritten. The trainer exports an
  initial state that has already settled against silence, so prewarming the stock LSTM
  fixtures changes nothing; this one starts away from the settled state, which makes
  it the case that shows whether prewarm does its job on an LSTM.
* `condition_dsp_lstm.nam` + `expected_condition_dsp_lstm_prewarmed.json` — a WaveNet
  whose nested `condition_dsp` is an LSTM, the one case where a WaveNet's prewarm
  length is longer than its receptive field. Assembled from two existing fixtures
  (`condition_dsp_mono.nam` with its `condition_dsp` swapped for `reference_lstm.nam`),
  so it adds no new weights.

* `expected_conv_head_zero_init.json`, `expected_post_stack_head_zero_init.json`,
  `expected_lstm_unsettled_zero_init.json` — the oracle with prewarm switched OFF
  (`NAM_ORACLE_ZERO_INIT=1`), on existing inputs. The reference for the opt-out path,
  `Model::from_nam_without_prewarm`, from the first sample.

* `lstm_unsettled_no_rate.nam` + `expected_lstm_unsettled_no_rate_prewarmed.json` +
  `expected_lstm_unsettled_no_rate_buffer_64.json` — `lstm_unsettled.nam` with its
  `sample_rate` key removed, and NAMCore's output for it at two buffer sizes. See
  "An LSTM whose file states no sample rate" below.

An LSTM whose file states no sample rate
----------------------------------------
Every other LSTM listed here carries a `sample_rate`, and `check_lstm_has_sample_rate`
keeps it that way. Without one the two implementations differ, by design:

* NAMCore does not know the rate (it holds `-1`), so `GetPrewarmSamples()` is 1 where a
  48 kHz file gives 24000. `DSP::prewarm` pushes silence in whole buffers of the size
  given to `Reset`, so what such a model actually gets is one buffer of silence, and
  the state it starts from depends on the host's buffer size.
* nam-rs is never told a buffer size. It takes the unknown rate as its 48 kHz default
  and pushes half a second of it, 24000 samples, which settles the model.

The oracle harness resets with a buffer as long as the input it is given, so the length
of the input decides how much silence NAMCore pushed:

* `expected_lstm_unsettled_no_rate_prewarmed.json` is the whole of `input_lstm.json`,
  so a 2048-sample buffer. This model comes to rest in about 1350 samples of silence
  (run through nam-rs, its silent output last changes at sample 1352), so NAMCore is
  settled here, and its output is the same, value for value, as for the file that
  states 48 kHz. `main` checks that. nam-rs matches it from the first sample.
* `expected_lstm_unsettled_no_rate_buffer_64.json` is the first 64 samples of the same
  input, so a 64-sample buffer: a short-buffer NAM Core run that shows the dependence.
  The NAM plugin itself resets with 2048 samples.
  NAMCore starts 0.35 away from its own settled output. nam-rs differs from it by
  that much; `Model::from_nam_without_prewarm` followed by 64 samples of silence
  reproduces it.

A `sample_rate` of `-1` is NAMCore's own value for a rate it does not know, and it
runs such a file exactly as it runs one with no key. `main` checks that too, on a
temporary file, so no fixture is committed for it. nam-rs takes `-1` as no rate
stated as well.

The Linear models and the WaveNet conditioned by one come from
`make_linear_fixtures.py`, and the Sequential ones from `make_sequential_fixtures.py`,
which wraps the Linear ones: run those two first, in that order.

Run from the repo root after building the oracle (tests/oracle/build.sh):
    python3 tests/fixtures/make_prewarm_fixtures.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "oracle"))
from oracle_gen import prewarm_samples, run_oracle  # noqa: E402

# Every fixture model nam-rs builds, minus two. wavenet_a2_feature_test.nam is a
# negative test. slimmable_wavenet.nam is left out because NAMCore's SlimmableWavenet
# wrapper reports a stale `GetPrewarmSamples() == 0` while its `prewarm()` still
# settles the inner WaveNet with that model's own count; nam-rs runs the file as the
# full-width WaveNet and reports that inner count.
MODELS = [
    "a2_activations_blended.nam",
    "a2_activations_gated.nam",
    "a2_blended.nam",
    "a2_bottleneck.nam",
    "a2_film.nam",
    "a2_gated.nam",
    "a2_grouped.nam",
    "a2_head1x1.nam",
    "a2_head_dilation.nam",
    "a2_layer1x1_film_gated.nam",
    "a2_layer1x1_film_none.nam",
    "activation_fasttanh.nam",
    "activation_hardswish.nam",
    "activation_hardtanh.nam",
    "activation_silu.nam",
    "activation_softsign.nam",
    "condition_dsp_linear.nam",
    "condition_dsp_lstm.nam",
    "condition_dsp_mono.nam",
    "conv_head.nam",
    "leaky_wavenet.nam",
    "linear_long.nam",
    "linear_short.nam",
    "linear_short_bias.nam",
    "lstm_unsettled.nam",
    "lstm_unsettled_no_rate.nam",
    "namcore_a2.nam",
    "post_stack_head.nam",
    "post_stack_head_hardswish.nam",
    "reference.nam",
    "reference_lstm.nam",
    "reference_lstm_standard.nam",
    "reference_standard.nam",
    "sequential_lstm_linear.nam",
    "sequential_nested.nam",
    "sequential_standard_linear_long.nam",
    "sequential_three.nam",
    "sequential_unsettled.nam",
    "sequential_wavenet_linear.nam",
    "slimmable_container.nam",
    "wavenet_condition_dsp.nam",
]

# (model, existing input, new prewarmed expectation)
PREWARMED_CASES = [
    ("reference_lstm.nam", "input_lstm.json", "expected_lstm_prewarmed.json"),
    (
        "reference_lstm_standard.nam",
        "input_lstm_standard.json",
        "expected_lstm_standard_prewarmed.json",
    ),
    ("lstm_unsettled.nam", "input_lstm.json", "expected_lstm_unsettled_prewarmed.json"),
    (
        "condition_dsp_lstm.nam",
        "input_lstm.json",
        "expected_condition_dsp_lstm_prewarmed.json",
    ),
    # The harness resets with a buffer as long as the input: 2048 samples here, which
    # is long enough for NAMCore to settle this model with its single buffer.
    (
        "lstm_unsettled_no_rate.nam",
        "input_lstm.json",
        "expected_lstm_unsettled_no_rate_prewarmed.json",
    ),
]

# The one LSTM that states no sample rate (see the module doc).
NO_RATE_LSTM = "lstm_unsettled_no_rate.nam"

# How much of `input_lstm.json` the short-buffer run of NO_RATE_LSTM is given. The
# harness resets with a buffer of that length, so this is the host buffer size.
SHORT_BUFFER = 64
SHORT_BUFFER_EXPECTED = f"expected_lstm_unsettled_no_rate_buffer_{SHORT_BUFFER}.json"


# (model, existing input, new zero-init expectation): the oracle with prewarm off.
ZERO_INIT_CASES = [
    ("conv_head.nam", "input_conv_head.json", "expected_conv_head_zero_init.json"),
    (
        "post_stack_head.nam",
        "input_post_stack_head.json",
        "expected_post_stack_head_zero_init.json",
    ),
    ("lstm_unsettled.nam", "input_lstm.json", "expected_lstm_unsettled_zero_init.json"),
]


def make_lstm_unsettled():
    """Write lstm_unsettled.nam: reference_lstm.nam with a displaced initial state.

    LSTM weights are laid out per layer as W (4H x (I+H)), b (4H), h0 (H), c0 (H),
    then the head. Only h0 and c0 change.
    """
    with open(os.path.join(HERE, "reference_lstm.nam")) as f:
        model = json.load(f)
    cfg = model["config"]
    assert cfg["num_layers"] == 1, cfg
    hidden, inputs = cfg["hidden_size"], cfg["input_size"]
    start = 4 * hidden * (inputs + hidden) + 4 * hidden
    weights = model["weights"]
    assert len(weights) == start + 2 * hidden + hidden + 1, len(weights)
    for j in range(hidden):
        sign = 1.0 if j % 2 == 0 else -1.0
        weights[start + j] = 0.75 * sign  # h0
        weights[start + hidden + j] = -1.5 * sign  # c0
    with open(os.path.join(HERE, "lstm_unsettled.nam"), "w") as f:
        json.dump(model, f)


def make_lstm_unsettled_no_rate():
    """Write lstm_unsettled_no_rate.nam: lstm_unsettled.nam without its `sample_rate`."""
    with open(os.path.join(HERE, "lstm_unsettled.nam")) as f:
        model = json.load(f)
    del model["sample_rate"]
    with open(os.path.join(HERE, NO_RATE_LSTM), "w") as f:
        json.dump(model, f)


def make_condition_dsp_lstm():
    """Write condition_dsp_lstm.nam: condition_dsp_mono.nam conditioned by an LSTM."""
    with open(os.path.join(HERE, "condition_dsp_mono.nam")) as f:
        model = json.load(f)
    with open(os.path.join(HERE, "reference_lstm.nam")) as f:
        model["config"]["condition_dsp"] = json.load(f)
    with open(os.path.join(HERE, "condition_dsp_lstm.nam"), "w") as f:
        json.dump(model, f)


def check_lstm_has_sample_rate(name, model):
    """Every LSTM in `model`, wherever it is nested, states its sample rate."""
    if model["architecture"] == "LSTM":
        if name == NO_RATE_LSTM:
            assert "sample_rate" not in model, f"{name}: meant to state no sample_rate"
        else:
            assert "sample_rate" in model, f"{name}: LSTM without sample_rate (see module doc)"
    config = model["config"] if isinstance(model["config"], dict) else {}
    nested = config.get("condition_dsp")
    if nested:
        check_lstm_has_sample_rate(f"{name} condition_dsp", nested)
    for i, sub in enumerate(config.get("submodels", [])):
        check_lstm_has_sample_rate(f"{name}#{i}", sub["model"])
    for i, child in enumerate(config.get("models", [])):
        check_lstm_has_sample_rate(f"{name} child {i}", child)


def oracle_no_rate_lstm(td):
    """Oracle NO_RATE_LSTM at a short buffer, and check what the module doc says of it."""
    path = os.path.join(HERE, NO_RATE_LSTM)
    with open(os.path.join(HERE, "input_lstm.json")) as f:
        signal = json.load(f)

    # A long buffer settles it: the same output as the file that states its rate.
    with open(os.path.join(HERE, "expected_lstm_unsettled_no_rate_prewarmed.json")) as f:
        settled = json.load(f)
    with open(os.path.join(HERE, "expected_lstm_unsettled_prewarmed.json")) as f:
        stated = json.load(f)
    assert settled == stated, (
        f"{NO_RATE_LSTM}: a {len(signal)}-sample buffer no longer settles it in NAMCore"
    )

    short = run_oracle(path, signal[:SHORT_BUFFER])
    assert short != settled[:SHORT_BUFFER], (
        f"{NO_RATE_LSTM}: NAMCore is settled after one {SHORT_BUFFER}-sample buffer; "
        "the short-buffer fixture shows nothing"
    )
    with open(os.path.join(HERE, SHORT_BUFFER_EXPECTED), "w") as f:
        json.dump(short, f)
    print(f"{NO_RATE_LSTM}: oracled {len(short)} samples at a {SHORT_BUFFER}-sample buffer"
          f" -> {SHORT_BUFFER_EXPECTED}")

    # `"sample_rate": -1` is NAMCore's value for a rate it does not know: the same
    # count and the same output as no key at all, at either buffer size.
    with open(path) as f:
        model = json.load(f)
    model["sample_rate"] = -1
    minus_one = os.path.join(td, "minus_one.nam")
    with open(minus_one, "w") as f:
        json.dump(model, f)
    assert prewarm_samples(minus_one) == prewarm_samples(path) == 1
    assert run_oracle(minus_one, signal) == settled
    assert run_oracle(minus_one, signal[:SHORT_BUFFER]) == short
    print(f"{NO_RATE_LSTM}: NAMCore runs it the same with \"sample_rate\": -1")


def main():
    make_lstm_unsettled()
    make_lstm_unsettled_no_rate()
    make_condition_dsp_lstm()
    counts = {}
    with tempfile.TemporaryDirectory() as td:
        for name in MODELS:
            path = os.path.join(HERE, name)
            with open(path) as f:
                model = json.load(f)
            check_lstm_has_sample_rate(name, model)
            counts[name] = prewarm_samples(path)
            if model["architecture"] == "SlimmableContainer":
                for i, sub in enumerate(model["config"]["submodels"]):
                    sub_path = os.path.join(td, f"sub{i}.nam")
                    with open(sub_path, "w") as f:
                        json.dump(sub["model"], f)
                    counts[f"{name}#{i}"] = prewarm_samples(sub_path)
    with open(os.path.join(HERE, "prewarm_samples.json"), "w") as f:
        json.dump(counts, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"wrote prewarm_samples.json ({len(counts)} entries)")

    for model_file, input_file, expected_file in PREWARMED_CASES:
        with open(os.path.join(HERE, input_file)) as f:
            signal = json.load(f)
        expected = run_oracle(os.path.join(HERE, model_file), signal)
        with open(os.path.join(HERE, expected_file), "w") as f:
            json.dump(expected, f)
        print(f"{model_file}: oracled {len(expected)} prewarmed samples -> {expected_file}")

    with tempfile.TemporaryDirectory() as td:
        oracle_no_rate_lstm(td)

    for model_file, input_file, expected_file in ZERO_INIT_CASES:
        with open(os.path.join(HERE, input_file)) as f:
            signal = json.load(f)
        expected = run_oracle(os.path.join(HERE, model_file), signal, zero_init=True)
        with open(os.path.join(HERE, expected_file), "w") as f:
            json.dump(expected, f)
        print(f"{model_file}: oracled {len(expected)} zero-init samples -> {expected_file}")


if __name__ == "__main__":
    main()
