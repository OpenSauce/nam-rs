#!/usr/bin/env bash
# Times nam-rs against NAM Core on the same models, signal, block sizes and machine,
# single thread, and prints a markdown table (also tests/oracle/build/bench/results.md).
# Linux; untested elsewhere.
#
# Both sides are built with and without -march / target-cpu=native: nam-rs with this
# crate's release profile, NAM Core with CMake Release (-O3) and IPO. NAM Core's two
# speed switches run apart and together, so each row says which one fired:
#   exact     the generic WaveNet with std::tanh, the engine nam-rs ports
#   fast tanh Activation::enable_fast_tanh() (LSTM and tanh WaveNets only)
#   A2 fast   NAM_ENABLE_A2_FAST (only a WaveNet of the A2-Full or A2-Lite shape)
#   shipping  both, as plugins run it
# A model lists the switches that do nothing on it; those rows print n/a, not a timing
# of the same code as the row above.
#
# The portable nam-rs build must be within the parity bounds of tests/common (ESR and
# scaled per-sample error) of NAM Core, exact, or this script fails. Native builds may
# contract to FMA and change Eigen's packets, so their difference is only reported.
# The comparison is on the timed tail: NAM Core prewarms in chunks of the block size,
# nam-rs once at load, and a stable LSTM has converged by then.
#
# NAM_BENCH_SAMPLES sets the timed samples per run (default 2^19, a multiple of 512);
# NAM_BENCH_CPU the core it is pinned to when taskset exists. Pin the governor to
# `performance` for numbers worth publishing.
set -euo pipefail
# The engines print C-locale numbers; printf and awk must read them that way.
export LC_ALL=C

BLOCKS=(64 128 256 512)
# label|file|engine=why,... for the rows whose switch does nothing on that model.
MODELS=(
  "WaveNet standard (A1)|tests/fixtures/reference_standard.nam|a2-fast=not of the A2 shape"
  "LSTM standard|tests/fixtures/reference_lstm_standard.nam|a2-fast=WaveNet only"
  "A2 (NAM Core example)|tests/fixtures/namcore_a2.nam|fast-tanh=no tanh in the model"
)
SAMPLES=${NAM_BENCH_SAMPLES:-524288}

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)
work="$here/build/bench"
bin="$work/bin"
out="$work/out"
mkdir -p "$bin" "$out"

core="$here/NeuralAmpModelerCore"
if [[ ! -f "$core/NAM/dsp.h" || ! -f "$core/Dependencies/eigen/Eigen/Core" ]]; then
  echo "error: the NAM Core submodule is missing; see tests/oracle/README.md, Build" >&2
  exit 1
fi

# RUSTFLAGS is part of the variant, so each gets its own target directory.
build_rust() {
  local name=$1 flags=$2
  ( cd "$root"
    RUSTFLAGS="$flags" CARGO_TARGET_DIR="$work/target-$name" \
      cargo build --quiet --locked --release --example bench_compare )
  cp "$work/target-$name/release/examples/bench_compare" "$bin/$name"
}
build_rust nam-rs ""
build_rust nam-rs-native "-C target-cpu=native"

cmake -S "$here" -B "$work/cmake" -DCMAKE_BUILD_TYPE=Release > /dev/null
for variant in generic generic_native a2fast a2fast_native; do
  cmake --build "$work/cmake" --target "nam_bench_$variant" -j "$(nproc)" > /dev/null
  cp "$work/cmake/nam_bench_$variant" "$bin/"
done

total=$((49152 + SAMPLES))
"$bin/nam-rs" signal "$total" "$out/signal-rs.f32"
"$bin/nam_bench_generic" --signal "$total" "$out/signal-core.f32"
if ! cmp -s "$out/signal-rs.f32" "$out/signal-core.f32"; then
  echo "error: the Rust and C++ harnesses generate different input signals" >&2
  exit 1
fi
rm -f "$out"/signal-*.f32

# name|label|command|flag. The reference comes first: every other engine's output is
# compared against it.
ENGINES=(
  "exact|NAM Core, exact|nam_bench_generic|"
  "exact-native|NAM Core, exact, native|nam_bench_generic_native|"
  "fast-tanh|NAM Core, fast tanh|nam_bench_generic|--fast-tanh"
  "a2-fast|NAM Core, A2 fast|nam_bench_a2fast|"
  "shipping|NAM Core, shipping|nam_bench_a2fast|--fast-tanh"
  "shipping-native|NAM Core, shipping, native|nam_bench_a2fast_native|--fast-tanh"
  "nam-rs|nam-rs|nam-rs run|"
  "nam-rs-native|nam-rs, native|nam-rs-native run|"
)

pin=()
if command -v taskset > /dev/null; then
  pin=(taskset -c "${NAM_BENCH_CPU:-0}")
fi

cpu=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//') || true
governor=$(cat "/sys/devices/system/cpu/cpu${NAM_BENCH_CPU:-0}/cpufreq/scaling_governor" \
  2>/dev/null) \
  || governor=unknown
results="$work/results.md"
{
  echo "- CPU: ${cpu:-$(uname -m)} (governor: $governor), pinned: ${pin[*]:-no}"
  echo "- $(rustc --version), $(c++ --version | head -n1)"
  echo "- nam-rs $(git -C "$root" rev-parse --short HEAD)," \
    "NAM Core $(git -C "$core" rev-parse --short HEAD)"
  echo "- $SAMPLES timed samples per run after a 49152-sample warm-up;" \
    "µs/sample, median / p99 over blocks; RT is the real-time multiple at 48 kHz" \
    "from the 128-sample median"
  echo "- Difference from NAM Core, exact: max per-sample error / ESR over the timed part" \
    "after the warm-up, worst over the block sizes. * must be within the parity bounds" \
    "of tests/common; the former fixed bound was 1e-5 per sample"
  echo "- Shipping is fast tanh and A2 fast together; where one of them is n/a, it is" \
    "the other one alone"
} > "$results"

failed=0
for entry in "${MODELS[@]}"; do
  IFS='|' read -r model_label model_file skips <<< "$entry"
  model="$root/$model_file"
  {
    echo
    echo "### $model_label"
    echo
    printf '| Engine |'
    printf ' %s |' "${BLOCKS[@]}"
    echo ' RT | Difference |'
    printf '|---|'
    printf -- '---:|%.0s' "${BLOCKS[@]}"
    echo '---:|---:|'
  } >> "$results"
  for engine in "${ENGINES[@]}"; do
    IFS='|' read -r name label command flag <<< "$engine"
    why=""
    IFS=',' read -r -a skip_list <<< "$skips"
    for skip in "${skip_list[@]}"; do
      [[ ${skip%%=*} == "$name" ]] && why=${skip#*=}
    done
    if [[ -n $why ]]; then
      row="| $label |"
      for _ in "${BLOCKS[@]}"; do row+=" — |"; done
      echo "$row — | n/a: $why |" >> "$results"
      continue
    fi
    read -r -a cmd <<< "$command"
    cmd[0]="$bin/${cmd[0]}"
    row="| $label |"
    rt=""
    worst_max=0
    worst_esr=0
    pass=1
    for block in "${BLOCKS[@]}"; do
      file="$out/$name-$block.f32"
      # A failed run behind `< <(...)` leaves only an empty read.
      median=""
      read -r median p99 _ < <("${pin[@]}" "${cmd[@]}" "$model" "$block" "$SAMPLES" \
        "$file" ${flag:+"$flag"}) || true
      if [[ -z $median ]]; then
        echo "error: $label failed on $model_label at block $block" >&2
        exit 1
      fi
      row+=" $median / $p99 |"
      if [[ $block == 128 ]]; then
        rt=$(awk -v m="$median" 'BEGIN { printf "%.0f×", 1e6 / 48000 / m }')
      fi
      if [[ $name != exact ]]; then
        read -r max_err esr ok < <("$bin/nam-rs" compare "$out/exact-$block.f32" "$file")
        worst_max=$(awk -v a="$worst_max" -v b="$max_err" 'BEGIN { print (b > a) ? b : a }')
        worst_esr=$(awk -v a="$worst_esr" -v b="$esr" 'BEGIN { print (b > a) ? b : a }')
        [[ $ok == 1 ]] || pass=0
      fi
    done
    difference=$(printf '%.1e / %.1e' "$worst_max" "$worst_esr")
    case $name in
      exact) difference="—" ;;
      nam-rs)
        difference+="*"
        if [[ $pass != 1 ]]; then
          echo "error: $label on $model_label is outside the parity bounds" \
            "($difference)" >&2
          failed=1
        fi
        ;;
    esac
    echo "$row $rt | $difference |" >> "$results"
    echo "$model_label: $label done" >&2
  done
  rm -f "$out"/*.f32
done

cat "$results"
exit "$failed"
