#!/usr/bin/env python3
"""Generate the Linear parity fixtures, oracled by NAM Core.

A Linear model is an impulse response: `receptive_field` taps, then one bias if
`bias` is set. The taps are in causal order, `weights[0]` on the current sample.
That is NAM Core's reading of the file, and these fixtures pin nam-rs to it.

* `linear_short.nam` — 61 taps, no bias. NAM Core convolves it directly.
* `linear_short_bias.nam` — 64 taps and a bias. Direct convolution again. On silence
  it outputs its bias from the first sample, so it has nothing to prewarm.
* `linear_long.nam` — 6000 taps, no bias. Above 1024 taps NAM Core switches to its
  partitioned-FFT convolution (`select_implementation` in `NAM/linear.cpp`), and at
  this length it runs partitions of every size from 128 samples to 2048. This is
  the fixture that says nam-rs's direct convolution stays within the parity bounds
  of NAM Core's FFT one.
* `condition_dsp_linear.nam` — `condition_dsp_mono.nam` with its nested
  `condition_dsp` swapped for `linear_short_bias.nam`: a Linear nested in a WaveNet.

Each gets an `expected_<name>.json`, the oracle's default (prewarmed) run on an
existing input. The responses are seeded noise under an exponential decay, scaled so
the taps' squares sum to 1/4: noise comes out at about half the level it went in,
which keeps the outputs near full scale without going far over it.

Every file carries a `sample_rate`. NAM Core's Linear resamples its response when it
is reset at another rate than the file's, and refuses a reset at an unknown rate, so
the oracle has to be told the rate to run at. nam-rs never resamples.

Run from the repo root after building the oracle (tests/oracle/build.sh):
    python3 tests/fixtures/make_linear_fixtures.py
Then run make_prewarm_fixtures.py, which records NAM Core's prewarm length for these
files in prewarm_samples.json.
"""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "oracle"))
from oracle_gen import run_oracle  # noqa: E402

SAMPLE_RATE = 48000

# (name, taps, decay in taps, bias or None, seed, existing input)
CASES = [
    ("linear_short", 61, 12.0, None, 4501, "input.json"),
    ("linear_short_bias", 64, 9.0, 0.1, 4502, "input.json"),
    ("linear_long", 6000, 900.0, None, 4503, "input_standard.json"),
]

# (name, outer model, nested Linear, existing input)
NESTED_CASES = [
    ("condition_dsp_linear", "condition_dsp_mono.nam", "linear_short_bias.nam", "input.json"),
]


def response(taps, decay, seed):
    """Seeded noise under an exponential decay, squares summing to 1/4."""
    rng = random.Random(seed)
    raw = [rng.uniform(-1.0, 1.0) * math.exp(-k / decay) for k in range(taps)]
    scale = 0.5 / math.sqrt(sum(v * v for v in raw))
    # Nine significant digits: enough to pin each f32, without the noise digits.
    return [float(f"{v * scale:.9g}") for v in raw]


def write_linear(name, taps, decay, bias, seed):
    weights = response(taps, decay, seed)
    if bias is not None:
        weights.append(bias)
    model = {
        "version": "0.5.4",
        "architecture": "Linear",
        "config": {"receptive_field": taps, "bias": bias is not None},
        "weights": weights,
        "sample_rate": SAMPLE_RATE,
    }
    assert len(weights) == taps + (bias is not None)
    with open(os.path.join(HERE, f"{name}.nam"), "w") as f:
        json.dump(model, f)


def write_nested(name, outer_file, linear_file):
    with open(os.path.join(HERE, outer_file)) as f:
        model = json.load(f)
    with open(os.path.join(HERE, linear_file)) as f:
        nested = json.load(f)
    # NAM Core refuses a condition_dsp at another sample rate than its parent.
    assert model["sample_rate"] == nested["sample_rate"], (outer_file, linear_file)
    model["config"]["condition_dsp"] = nested
    with open(os.path.join(HERE, f"{name}.nam"), "w") as f:
        json.dump(model, f)


def oracle(name, input_file):
    with open(os.path.join(HERE, input_file)) as f:
        signal = json.load(f)
    expected = run_oracle(os.path.join(HERE, f"{name}.nam"), signal)
    with open(os.path.join(HERE, f"expected_{name}.json"), "w") as f:
        json.dump(expected, f)
    print(f"{name}.nam: oracled {len(expected)} samples on {input_file}")


def main():
    for name, taps, decay, bias, seed, input_file in CASES:
        write_linear(name, taps, decay, bias, seed)
        oracle(name, input_file)
    for name, outer_file, linear_file, input_file in NESTED_CASES:
        write_nested(name, outer_file, linear_file)
        oracle(name, input_file)


if __name__ == "__main__":
    main()
