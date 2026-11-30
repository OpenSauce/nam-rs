#!/usr/bin/env python3
"""Generate the Sequential parity fixtures, oracled by NAM Core.

A Sequential file is a wrapper around complete child models that run in series: each
entry of `config.models` is a whole `.nam` file, with its own version, architecture,
config and weights, and the wrapper's own `weights` are empty. NAM Core's
`example_models` has none, so these are assembled from fixtures that are already
committed. They add no new weights.

* `sequential_wavenet_linear.nam` — `reference.nam`, then `linear_short.nam`: an amp
  model followed by an impulse response, which is what the architecture is for.
* `sequential_lstm_linear.nam` — `reference_lstm.nam`, then `linear_short_bias.nam`.
* `sequential_three.nam` — `reference.nam`, `reference_lstm.nam`, then
  `linear_short_bias.nam`: a chain of three, one of each architecture. The wrapper
  states no `sample_rate`, so NAM Core takes the rate from the children.
* `sequential_unsettled.nam` — `lstm_unsettled.nam`, then `linear_short_bias.nam`. The
  LSTM does not start settled, so this is the chain that needs its prewarm. On
  silence the settled LSTM puts out a constant that is not zero, so the Linear behind
  it settles with that constant in its history, not with silence.
* `sequential_nested.nam` — a `SlimmableContainer` (`linear_short.nam` below 0.5,
  `reference.nam` above), then a Sequential of `linear_short_bias.nam` and
  `leaky_wavenet.nam`: a container as a child, and a Sequential as a child.

Each gets an `expected_<name>.json`, the oracle's default (prewarmed) run on an
existing input. `sequential_wavenet_linear` and `sequential_unsettled` also get an
`expected_<name>_zero_init.json`, the oracle with prewarm switched off: the reference
for `Model::from_nam_without_prewarm`, where every child starts zero-filled (an LSTM
from the state its file stores).

NAM Core prewarms a Sequential as a chain: silence through all the children in
series, for the sum of their own prewarm lengths rounded up to a whole number of
buffers. The harness resets a model with one buffer as long as the input, 2048
samples for the five above, so each of those chains has run long enough to settle all
the way down: a later child has had its history filled with the settled output of the
one before it. A host with a shorter buffer gets a NAM Core start that depends on
that buffer. nam-rs always starts from the settled state, which is the one those
files record.

* `sequential_standard_linear_long.nam` — `reference_standard.nam`, then
  `linear_long.nam`: the chain at the size a real one has, NAM's standard WaveNet
  (prewarm 4093) followed by a 6000-tap impulse response. Here the buffer decides.
  The chain needs 4092 + 5999 samples of silence to settle, and NAM Core pushes 4093
  rounded up to a whole buffer. It gets two outputs, both on `input_namcore_a2.json`:

  * `expected_sequential_standard_linear_long.json`, from a run on all 12288
    samples. One buffer of that length is more than the chain needs, so this is the
    settled start, and the reference for nam-rs. Only the first 4096 samples of the
    output are kept: the two starts differ for about 3400 samples and no longer, and
    the rest is 120 kB that would show nothing more. (Running the oracle on a
    4096-sample input would not give this file. That is a 4096-sample buffer, which
    does not settle the chain.)
  * `expected_sequential_standard_linear_long_buffer_2048.json`, on the first 2048
    samples. That is the buffer the NAM plugin resets a model with as it loads one.
    NAM Core pushes 4096 samples of silence, and starts with the end of the
    WaveNet's startup transient still in the impulse response's history. nam-rs
    does not match this one, and `tests/prewarm.rs` holds it to that.

Every child that states a `sample_rate` states the same one: NAM Core refuses a chain
whose rates differ, and its Linear refuses to run at an unknown one.
`reference_standard.nam` states none, which matches anything. An LSTM child always
states its rate, because the length of its prewarm follows from it.

Run from the repo root after building the oracle (tests/oracle/build.sh):
    python3 tests/fixtures/make_sequential_fixtures.py
Then run make_prewarm_fixtures.py, which records NAM Core's prewarm length for these
files in prewarm_samples.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "oracle"))
from oracle_gen import run_oracle  # noqa: E402

SAMPLE_RATE = 48000

# A child is the name of a committed fixture, ("sequential", [children]) or
# ("container", [(max_value, child), ...]).
#
# (name, children, whether the wrapper states the sample rate, existing input)
CASES = [
    ("sequential_wavenet_linear", ["reference.nam", "linear_short.nam"], True, "input.json"),
    (
        "sequential_lstm_linear",
        ["reference_lstm.nam", "linear_short_bias.nam"],
        True,
        "input_lstm.json",
    ),
    (
        "sequential_three",
        ["reference.nam", "reference_lstm.nam", "linear_short_bias.nam"],
        False,
        "input.json",
    ),
    (
        "sequential_unsettled",
        ["lstm_unsettled.nam", "linear_short_bias.nam"],
        True,
        "input_lstm.json",
    ),
    (
        "sequential_nested",
        [
            ("container", [(0.5, "linear_short.nam"), (1.0, "reference.nam")]),
            ("sequential", ["linear_short_bias.nam", "leaky_wavenet.nam"]),
        ],
        True,
        "input.json",
    ),
]

# The cases that are also oracled with prewarm off.
ZERO_INIT = ["sequential_wavenet_linear", "sequential_unsettled"]

# The chain at realistic size: (name, children, existing input). Oracled on the whole
# input, and again on its first SHORT_BUFFER samples: the harness resets a model with
# one buffer as long as its input, so the length of the input is the buffer size. Of
# the long run, the first SETTLED_KEPT samples of output are written.
REALISTIC = (
    "sequential_standard_linear_long",
    ["reference_standard.nam", "linear_long.nam"],
    "input_namcore_a2.json",
)
SHORT_BUFFER = 2048
SETTLED_KEPT = 4096


def wrapper(architecture, config, with_rate=True):
    """A model that holds other models and has no weights of its own."""
    model = {"version": "0.7.0", "architecture": architecture, "config": config, "weights": []}
    if with_rate:
        model["sample_rate"] = SAMPLE_RATE
    return model


def child(spec):
    if isinstance(spec, str):
        with open(os.path.join(HERE, spec)) as f:
            model = json.load(f)
        rate = model.get("sample_rate")
        # A rate that is not stated matches anything, but an LSTM has to state its.
        assert rate == SAMPLE_RATE or (rate is None and model["architecture"] != "LSTM"), spec
        return model
    kind, parts = spec
    if kind == "sequential":
        return sequential(parts)
    assert kind == "container", kind
    submodels = [{"max_value": max_value, "model": child(part)} for max_value, part in parts]
    return wrapper("SlimmableContainer", {"submodels": submodels})


def sequential(children, with_rate=True):
    return wrapper("Sequential", {"models": [child(spec) for spec in children]}, with_rate)


def main():
    for name, children, with_rate, input_file in CASES:
        path = os.path.join(HERE, f"{name}.nam")
        with open(path, "w") as f:
            json.dump(sequential(children, with_rate), f)
        with open(os.path.join(HERE, input_file)) as f:
            signal = json.load(f)
        expected = run_oracle(path, signal)
        with open(os.path.join(HERE, f"expected_{name}.json"), "w") as f:
            json.dump(expected, f)
        print(f"{name}.nam: oracled {len(expected)} samples on {input_file}")
        if name in ZERO_INIT:
            expected = run_oracle(path, signal, zero_init=True)
            with open(os.path.join(HERE, f"expected_{name}_zero_init.json"), "w") as f:
                json.dump(expected, f)
            print(f"{name}.nam: oracled {len(expected)} zero-init samples on {input_file}")

    name, children, input_file = REALISTIC
    path = os.path.join(HERE, f"{name}.nam")
    with open(path, "w") as f:
        json.dump(sequential(children), f)
    with open(os.path.join(HERE, input_file)) as f:
        signal = json.load(f)
    for buffer, kept, suffix in [
        (len(signal), SETTLED_KEPT, ""),
        (SHORT_BUFFER, SHORT_BUFFER, f"_buffer_{SHORT_BUFFER}"),
    ]:
        expected = run_oracle(path, signal[:buffer])[:kept]
        with open(os.path.join(HERE, f"expected_{name}{suffix}.json"), "w") as f:
            json.dump(expected, f)
        print(
            f"{name}.nam: oracled on {buffer} samples of {input_file} in one buffer, "
            f"kept the first {len(expected)}"
        )


if __name__ == "__main__":
    main()
