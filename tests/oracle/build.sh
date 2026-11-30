#!/usr/bin/env bash
# Configure + build the NAMCore oracle (Release). Produces tests/oracle/build/oracle.
# Run it again whenever oracle.cpp, CMakeLists.txt or the NAMCore submodule changes:
# oracle_gen.py refuses a binary older than any of them.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cmake -S "$here" -B "$here/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$here/build" -j
# The build succeeded, so the binary is up to date with everything it is built from.
# Stamp it with that time: make leaves the binary alone when a changed file does not
# end up in it (CMakeLists.txt, a header nothing includes), and oracle_gen.py's
# freshness check would otherwise keep refusing it.
touch "$here/build/oracle"
echo "built: $here/build/oracle"
