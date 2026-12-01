#!/usr/bin/env python3
"""Generate the NAM Core outputs that tests/secondary_activation.rs tells gate
activations apart with.

No new model is written. `a2_gated.nam` and `a2_blended.nam` are run with their
`secondary_activation` replaced, and only the oracle's output is committed. The test
makes the same change to the same files, so the model a reference belongs to is
`<base>` with the key set as below:

    expected_a2_gated_gate_tanh.json            a2_gated.nam,   "Tanh"
    expected_a2_gated_gate_tanh_sigmoid.json    a2_gated.nam,   ["Tanh", "Sigmoid"]
    expected_a2_blended_gate_sigmoid.json       a2_blended.nam, no key
    expected_a2_blended_gate_tanh_sigmoid.json  a2_blended.nam, ["Tanh", "Sigmoid"]

Together with the two committed outputs of the files as they are (`a2_gated.nam` gates
with Sigmoid, `a2_blended.nam` with Tanh) that is three gates for each file: all
Sigmoid, all Tanh, and one of each. The script checks that NAM Core's outputs for the
three are far enough apart for a test to tell which gate ran.

Run from the repo root after building the oracle (tests/oracle/build.sh) and after
make_a2_synthetic_fixtures.py, whose files this reads:
    python3 tests/fixtures/make_gate_activation_fixtures.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "oracle"))
from oracle_gen import run_oracle  # noqa: E402

NO_KEY = object()

# base -> [(suffix of the output file, or None for the committed output of the file
# as it is, secondary_activation)]
CASES = {
    "gated": [
        (None, ["Sigmoid", "Sigmoid"]),
        ("gate_tanh", "Tanh"),
        ("gate_tanh_sigmoid", ["Tanh", "Sigmoid"]),
    ],
    "blended": [
        ("gate_sigmoid", NO_KEY),
        (None, ["Tanh", "Tanh"]),
        ("gate_tanh_sigmoid", ["Tanh", "Sigmoid"]),
    ],
}

# The parity bound on the error-to-signal ratio is 1e-10 (tests/common/mod.rs). Two
# references closer than this margin above it could not be told apart reliably.
MIN_ESR_BETWEEN_GATES = 1e-8


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def esr(got, want):
    return sum((g - w) ** 2 for g, w in zip(got, want)) / sum(w * w for w in want)


def main():
    for base, cases in CASES.items():
        model = load(f"a2_{base}.nam")
        signal = load(f"input_a2_{base}.json")
        outputs = {}
        for suffix, secondary in cases:
            layer = model["config"]["layers"][0]
            if secondary is NO_KEY:
                layer.pop("secondary_activation", None)
            else:
                layer["secondary_activation"] = secondary
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, "model.nam")
                with open(path, "w") as f:
                    json.dump(model, f)
                output = run_oracle(path, signal)
            if suffix is None:
                # The file as committed: its output is already a fixture.
                assert output == load(f"expected_a2_{base}.json"), base
                name = f"expected_a2_{base}.json"
            else:
                name = f"expected_a2_{base}_{suffix}.json"
                with open(os.path.join(HERE, name), "w") as f:
                    json.dump(output, f)
            outputs[name] = output
        names = list(outputs)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                apart = esr(outputs[a], outputs[b])
                assert apart > MIN_ESR_BETWEEN_GATES, f"{a} and {b}: ESR {apart:.1e}"
                print(f"{a} and {b}: ESR {apart:.2e} apart")


if __name__ == "__main__":
    main()
