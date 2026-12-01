#!/usr/bin/env python3
"""Run the NAMCore oracle: (model.nam, input.json) -> output list of floats.

Builds nothing; expects tests/oracle/build/oracle to exist and to be no older than
its sources (run build.sh first, and again whenever they change).
Reusable by later phases' fixture generators.

As a command:
    python3 tests/oracle/oracle_gen.py <model.nam> <input.json> <output.json>
    NAM_ORACLE_ZERO_INIT=1 python3 tests/oracle/oracle_gen.py <model.nam> <input.json> <output.json>
The first form is a prewarmed run; the second switches prewarm off.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(HERE, "build", "oracle")
HARNESS_SOURCES = [os.path.join(HERE, "oracle.cpp"), os.path.join(HERE, "CMakeLists.txt")]
NAMCORE_SOURCES = os.path.join(HERE, "NeuralAmpModelerCore", "NAM")
REBUILD = "bash tests/oracle/build.sh"
ZERO_INIT_VAR = "NAM_ORACLE_ZERO_INIT"


class StaleOracleError(RuntimeError):
    """The oracle binary is older than one of the files it is built from."""


def _sources():
    """What the binary is built from: the harness, its CMakeLists.txt, and NAMCore's
    own code (every .c/.cpp/.h under the submodule's NAM/).

    The submodule counts because a pin bump is exactly when a binary left over from
    the previous pin would produce wrong fixtures without a word. NAMCore's
    Dependencies/ (Eigen, AudioDSPTools) are left out: thousands of files, and they
    only move when NAMCore itself does.
    """
    yield from HARNESS_SOURCES
    for root, _dirs, files in os.walk(NAMCORE_SOURCES):
        for name in files:
            if name.endswith((".c", ".cpp", ".h")):
                yield os.path.join(root, name)


def require_fresh_oracle() -> None:
    """Refuse a missing binary, or one older than a source file.

    The build directory is gitignored, so nothing else ties the binary to the
    checkout: a binary built before a change to oracle.cpp keeps running, and keeps
    writing whatever the old harness wrote.

    The test is file modification times, so all it can say is "older than", not
    "different from". A fresh checkout stamps every file with the checkout time and
    can ask for a rebuild that changes nothing; that is the safe direction.
    build.sh stamps the binary when it finishes, so running it always clears this.
    """
    if not os.path.exists(ORACLE):
        raise FileNotFoundError(f"oracle binary not found at {ORACLE}; run {REBUILD}")
    built = os.stat(ORACLE).st_mtime_ns
    newest = max((s for s in _sources() if os.path.exists(s)), key=lambda s: os.stat(s).st_mtime_ns)
    if os.stat(newest).st_mtime_ns > built:
        repo = os.path.dirname(os.path.dirname(HERE))
        raise StaleOracleError(
            f"oracle binary {os.path.relpath(ORACLE, repo)} is older than its source "
            f"{os.path.relpath(newest, repo)}; rebuild it with: {REBUILD}"
        )


def run_oracle(model_path: str, input_values, zero_init: bool = False) -> list:
    """Run the oracle. Prewarmed by default (NAMCore's own behaviour); `zero_init=True`
    switches prewarm off, which is what `Model::from_nam_without_prewarm` reproduces.

    Only the argument decides. A NAM_ORACLE_ZERO_INIT inherited from the caller's
    environment is dropped, so it cannot change what a fixture generator writes. The
    command-line entry point below is what reads that variable.
    """
    require_fresh_oracle()
    env = dict(os.environ)
    env.pop(ZERO_INIT_VAR, None)
    if zero_init:
        env[ZERO_INIT_VAR] = "1"
    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "in.json")
        out_path = os.path.join(td, "out.json")
        with open(in_path, "w") as f:
            json.dump([float(x) for x in input_values], f)
        subprocess.run([ORACLE, model_path, in_path, out_path], check=True, env=env)
        with open(out_path) as f:
            return json.load(f)


def prewarm_samples(model_path: str) -> int:
    """NAMCore's GetPrewarmSamples() for a model: the reference prewarm length."""
    require_fresh_oracle()
    out = subprocess.run(
        [ORACLE, "--prewarm-samples", model_path], check=True, capture_output=True, text=True
    )
    return int(out.stdout.strip())


def main(argv) -> int:
    if len(argv) != 4:
        print("usage: oracle_gen.py <model.nam> <input.json> <output.json>", file=sys.stderr)
        print(f"       {ZERO_INIT_VAR}=1 switches prewarm off", file=sys.stderr)
        return 2
    # Same rule as the binary itself: exactly "1" switches prewarm off.
    zero_init = os.environ.get(ZERO_INIT_VAR) == "1"
    with open(argv[2]) as f:
        xs = json.load(f)
    try:
        ys = run_oracle(argv[1], xs, zero_init=zero_init)
    except (FileNotFoundError, StaleOracleError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    with open(argv[3], "w") as f:
        json.dump(ys, f)
    mode = "zero-init" if zero_init else "prewarmed"
    print(f"wrote {len(ys)} {mode} samples to {argv[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
