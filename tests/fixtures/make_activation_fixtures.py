#!/usr/bin/env python3
"""Generate the parity fixtures for Hardtanh, Softsign, SiLU, Hardswish and Fasttanh,
oracled by the pinned NAM Core oracle.

Three kinds of file, so that each activation is held to NAM Core both as a function
and where a WaveNet uses one:

* `activation_<name>.nam`: a one-channel WaveNet in the A1 layout wired so that its
  output is the activation of its input and nothing else. Run on
  `input_activation_sweep.json`, a sweep of [-8, 8], the expected output is NAM
  Core's own curve for that activation, point by point.
* `a2_activations_gated.nam`, `a2_activations_blended.nam`: five-layer A2 WaveNets
  that use all five as the primary and as the secondary (gate) activation, in the
  dict form (`{"type": ...}`).
* `post_stack_head_hardswish.nam`: `post_stack_head.nam` with its head activation
  swapped for Hardswish.

Run from the repo root after building the oracle (tests/oracle/build.sh):
    python3 tests/fixtures/make_activation_fixtures.py
    python3 tests/fixtures/make_prewarm_fixtures.py   # records their prewarm lengths

`post_stack_head_hardswish.nam` is made from the committed `post_stack_head.nam`, so
run `make_post_stack_head.py` first if that file is being regenerated too.
"""
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE_DIR = os.path.join(HERE, "..", "oracle")
sys.path.insert(0, ORACLE_DIR)
sys.path.insert(0, HERE)
from oracle_gen import run_oracle  # noqa: E402
from make_a2_synthetic_fixtures import array_weight_count  # noqa: E402

# The names as a .nam file spells them, which are NAM Core's and, except for
# Fasttanh, torch.nn's. Fasttanh is NAM Core's own: the trainer builds an activation
# from torch.nn by name, and torch.nn has none called that.
ACTIVATIONS = ["Hardtanh", "Softsign", "SiLU", "Hardswish", "Fasttanh"]

# The sweep: every multiple of 1/128 in [-8, 8], all exact in f32. It lands on 0 and
# on the corners of the two piecewise activations (Hardtanh at -1 and 1, Hardswish at
# -3 and 3) and runs well past them.
SWEEP_STEPS_PER_UNIT = 128
SWEEP_LIMIT = 8
SWEEP = [
    i / SWEEP_STEPS_PER_UNIT
    for i in range(-SWEEP_LIMIT * SWEEP_STEPS_PER_UNIT, SWEEP_LIMIT * SWEEP_STEPS_PER_UNIT + 1)
]

N = 4096

# Weight scale of the two A2 cases. Larger than the other synthetic A2 fixtures'
# 0.15, so the pre-activations leave the stretch around zero where Hardtanh is the
# identity, and small enough that the output still peaks near 1. BLENDED mixes with
# an unbounded factor when the secondary is SiLU or Hardswish, so it takes less.
# The order of the activations over the layers matters to the same end: the first
# layer sees the input alone, which is too small to clip a Hardtanh there.
GAIN_GATED = 0.45
GAIN_BLENDED = 0.3


def write_json(name, value):
    with open(os.path.join(HERE, name), "w") as f:
        json.dump(value, f)


def pointwise_model(activation):
    """A WaveNet whose output is `activation(input)`.

    One channel, one layer, kernel size 1. In `export_weights` order: the rechannel
    (1), the layer's conv weight (1) and bias (0), its input mixin (0), its 1x1
    weight and bias (0, 0: they feed only the residual, which a single layer never
    passes on), the head rechannel (1) and `head_scale` (1). Every product is by 1
    or 0 and every sum adds 0, so the pre-activation is the input sample exactly and
    the output is its activation exactly.
    """
    layer = {
        "input_size": 1, "condition_size": 1, "head_size": 1, "channels": 1,
        "kernel_size": 1, "dilations": [1], "activation": activation,
        "gated": False, "head_bias": False,
    }
    return {
        "version": "0.5.4",
        "architecture": "WaveNet",
        "config": {"layers": [layer], "head": None, "head_scale": 1.0},
        "weights": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        "sample_rate": 48000,
    }


def oracle_model(model, signal):
    """Oracle a model that is not being committed."""
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "model.nam")
        with open(path, "w") as f:
            json.dump(model, f)
        return run_oracle(path, signal)


def make_pointwise():
    # The wiring is the claim these fixtures rest on, so check it on NAM Core with an
    # activation whose values are not in question: with ReLU the model must return
    # max(x, 0), bit for bit.
    relu = oracle_model(pointwise_model("ReLU"), SWEEP)
    assert relu == [max(x, 0.0) for x in SWEEP], "the pointwise model is not act(x)"

    write_json("input_activation_sweep.json", SWEEP)
    for activation in ACTIVATIONS:
        stem = activation.lower()
        nam_path = os.path.join(HERE, f"activation_{stem}.nam")
        with open(nam_path, "w") as f:
            json.dump(pointwise_model(activation), f)
        expected = run_oracle(nam_path, SWEEP)
        assert len(expected) == len(SWEEP)
        write_json(f"expected_activation_{stem}.json", expected)
        print(f"activation_{stem}.nam: oracled {len(expected)} points of {activation}")


def a2_model(layer, gain):
    n_w = array_weight_count(layer) + 1  # + head_scale
    weights = [math.sin(i * 0.137) * gain for i in range(n_w)]
    weights[-1] = 0.5  # head_scale
    return {
        "version": "0.7.0",
        "architecture": "WaveNet",
        "config": {"layers": [layer], "head": None, "head_scale": 0.5},
        "weights": weights,
        "sample_rate": 48000,
    }


def with_identity_for(model, activation, key):
    """`model` with `activation` replaced by the identity, which NAM Core has as a
    LeakyReLU of slope 1, in one position: `key` is `activation` (the primary) or
    `secondary_activation` (the gate)."""
    identity = {"type": "LeakyReLU", "negative_slope": 1.0}
    swapped = json.loads(json.dumps(model))
    for layer in swapped["config"]["layers"]:
        layer[key] = [identity if a == {"type": activation} else a for a in layer[key]]
    return swapped


def make_a2_case(name, gating, gain, primary, secondary):
    """A five-layer A2 WaveNet with one activation per layer, in the dict form."""
    layers = len(primary)
    layer = {
        "input_size": 1, "condition_size": 1, "channels": 4, "bottleneck": 4,
        "dilations": [2 ** i for i in range(layers)], "kernel_sizes": [3] * layers,
        "activation": [{"type": a} for a in primary],
        "gating_mode": [gating] * layers,
        "secondary_activation": [{"type": a} for a in secondary],
        "layer1x1": {"active": True, "groups": 1},
        "head": {"out_channels": 1, "kernel_size": 1, "bias": False},
    }
    assert sorted(primary) == sorted(ACTIVATIONS) == sorted(secondary)
    model = a2_model(layer, gain)
    nam_path = os.path.join(HERE, f"a2_{name}.nam")
    with open(nam_path, "w") as f:
        json.dump(model, f)

    signal = [math.sin(i * 0.021) * 0.5 + math.sin(i * 0.0037) * 0.2 for i in range(N)]
    write_json(f"input_a2_{name}.json", signal)
    expected = run_oracle(nam_path, signal)
    assert len(expected) == N
    write_json(f"expected_a2_{name}.json", expected)

    # Hardtanh is the identity on [-1, 1], so a model that never drives it past that
    # would pass with the activation left out. Check on NAM Core that it is driven,
    # as the primary activation and as the gate separately.
    clip_effects = []
    for key in ("activation", "secondary_activation"):
        unclipped = oracle_model(with_identity_for(model, "Hardtanh", key), signal)
        effect = max(abs(a - b) for a, b in zip(expected, unclipped))
        assert effect > 1e-3, f"{name}: Hardtanh as {key} never clips ({effect:.1e})"
        clip_effects.append(effect)
    peak = max(abs(y) for y in expected)
    print(
        f"a2_{name}.nam: {len(model['weights'])} weights; oracled {N} samples, "
        f"peak {peak:.3f}; Hardtanh clipping moves the output by up to "
        f"{clip_effects[0]:.2e} as the primary and {clip_effects[1]:.2e} as the gate"
    )


def make_post_stack_head():
    with open(os.path.join(HERE, "post_stack_head.nam")) as f:
        model = json.load(f)
    assert model["config"]["head"]["activation"] == "ReLU"
    model["config"]["head"]["activation"] = "Hardswish"
    nam_path = os.path.join(HERE, "post_stack_head_hardswish.nam")
    with open(nam_path, "w") as f:
        json.dump(model, f)
    with open(os.path.join(HERE, "input_post_stack_head.json")) as f:
        signal = json.load(f)
    expected = run_oracle(nam_path, signal)
    assert len(expected) == len(signal)
    write_json("expected_post_stack_head_hardswish.json", expected)
    print(f"post_stack_head_hardswish.nam: oracled {len(expected)} samples")


def main():
    make_pointwise()
    make_a2_case(
        "activations_gated", "gated", GAIN_GATED,
        primary=["SiLU", "Hardtanh", "Hardswish", "Fasttanh", "Softsign"],
        secondary=["Hardswish", "Fasttanh", "Hardtanh", "Softsign", "SiLU"],
    )
    make_a2_case(
        "activations_blended", "blended", GAIN_BLENDED,
        primary=["Fasttanh", "Hardswish", "SiLU", "Softsign", "Hardtanh"],
        secondary=["Softsign", "Hardtanh", "Hardswish", "Fasttanh", "SiLU"],
    )
    make_post_stack_head()


if __name__ == "__main__":
    main()
