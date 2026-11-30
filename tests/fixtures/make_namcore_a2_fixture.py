#!/usr/bin/env python3
"""Generate the parity fixture for NAM Core's `example_models/A2.nam`, oracled by NAMCore.

Copies the model verbatim out of the oracle submodule to tests/fixtures/namcore_a2.nam,
writes a deterministic input, and oracles every submodel of the SlimmableContainer.
The oracle harness always runs a container's default submodel, so each submodel is
written to a standalone temporary .nam and oracled on its own. Run from the repo root
after building the oracle (tests/oracle/build.sh):
    python3 tests/fixtures/make_namcore_a2_fixture.py
"""
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE_DIR = os.path.join(HERE, "..", "oracle")
sys.path.insert(0, ORACLE_DIR)
from oracle_gen import run_oracle  # noqa: E402

SOURCE = os.path.join(ORACLE_DIR, "NeuralAmpModelerCore", "example_models", "A2.nam")
# The model's receptive field is 6347 samples; leave a comparable steady-state stretch.
N = 12288


def main():
    nam_path = os.path.join(HERE, "namcore_a2.nam")
    shutil.copyfile(SOURCE, nam_path)
    with open(nam_path) as f:
        container = json.load(f)
    assert container["architecture"] == "SlimmableContainer", container["architecture"]

    signal = [math.sin(i * 0.021) * 0.5 + math.sin(i * 0.0037) * 0.2 for i in range(N)]
    with open(os.path.join(HERE, "input_namcore_a2.json"), "w") as f:
        json.dump(signal, f)

    submodels = container["config"]["submodels"]
    with tempfile.TemporaryDirectory() as td:
        for i, sub in enumerate(submodels):
            sub_path = os.path.join(td, f"sub{i}.nam")
            with open(sub_path, "w") as f:
                json.dump(sub["model"], f)
            expected = run_oracle(sub_path, signal)
            with open(os.path.join(HERE, f"expected_namcore_a2_{i}.json"), "w") as f:
                json.dump(expected, f)
            print(f"submodel {i} (max_value {sub['max_value']}): oracled {len(expected)} samples")


if __name__ == "__main__":
    main()
