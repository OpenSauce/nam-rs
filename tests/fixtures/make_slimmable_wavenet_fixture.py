#!/usr/bin/env python3
"""Oracle NAM Core's high-gain example model, slimmable_wavenet.nam.

The model (NAM Core v0.5.2 example_models, MIT) is already committed. Its output peaks
far above full scale, which makes it the one fixture where the size of an f32 rounding
error depends on the output level: the parity bound on a single sample scales with the
reference's peak for that reason (tests/common/mod.rs, issue #73).

Reuses the committed input_standard.json and writes expected_slimmable_wavenet.json,
a prewarmed NAMCore run, compared from the first sample by tests/parity.rs. Run from
the repo root after building the oracle (bash tests/oracle/build.sh):
    python3 tests/fixtures/make_slimmable_wavenet_fixture.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "oracle"))
from oracle_gen import run_oracle  # noqa: E402


def main():
    with open(os.path.join(HERE, "input_standard.json")) as f:
        signal = json.load(f)
    expected = run_oracle(os.path.join(HERE, "slimmable_wavenet.nam"), signal)
    out_path = os.path.join(HERE, "expected_slimmable_wavenet.json")
    with open(out_path, "w") as f:
        json.dump(expected, f)
    peak = max(abs(y) for y in expected)
    print(f"wrote {len(expected)} samples to {out_path} (peak {peak:.1f})")


if __name__ == "__main__":
    main()
