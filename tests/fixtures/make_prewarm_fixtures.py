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

Every LSTM listed here carries a `sample_rate`. That matters: without one NAMCore
prewarms a single sample (its sample rate is unknown, `-1`), whereas nam-rs assumes the
48 kHz default and prewarms half a second of it, so the two counts differ by design.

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
    "a2_blended.nam",
    "a2_bottleneck.nam",
    "a2_film.nam",
    "a2_gated.nam",
    "a2_grouped.nam",
    "a2_head1x1.nam",
    "a2_head_dilation.nam",
    "a2_layer1x1_film_gated.nam",
    "a2_layer1x1_film_none.nam",
    "condition_dsp_linear.nam",
    "condition_dsp_lstm.nam",
    "condition_dsp_mono.nam",
    "conv_head.nam",
    "leaky_wavenet.nam",
    "linear_long.nam",
    "linear_short.nam",
    "linear_short_bias.nam",
    "lstm_unsettled.nam",
    "namcore_a2.nam",
    "post_stack_head.nam",
    "reference.nam",
    "reference_lstm.nam",
    "reference_lstm_standard.nam",
    "reference_standard.nam",
    "sequential_lstm_linear.nam",
    "sequential_nested.nam",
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
]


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
        assert "sample_rate" in model, f"{name}: LSTM without sample_rate (see module doc)"
    config = model["config"] if isinstance(model["config"], dict) else {}
    nested = config.get("condition_dsp")
    if nested:
        check_lstm_has_sample_rate(f"{name} condition_dsp", nested)
    for i, sub in enumerate(config.get("submodels", [])):
        check_lstm_has_sample_rate(f"{name}#{i}", sub["model"])
    for i, child in enumerate(config.get("models", [])):
        check_lstm_has_sample_rate(f"{name} child {i}", child)


def main():
    make_lstm_unsettled()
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

    for model_file, input_file, expected_file in ZERO_INIT_CASES:
        with open(os.path.join(HERE, input_file)) as f:
            signal = json.load(f)
        expected = run_oracle(os.path.join(HERE, model_file), signal, zero_init=True)
        with open(os.path.join(HERE, expected_file), "w") as f:
            json.dump(expected, f)
        print(f"{model_file}: oracled {len(expected)} zero-init samples -> {expected_file}")


if __name__ == "__main__":
    main()
