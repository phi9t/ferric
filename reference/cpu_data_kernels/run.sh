#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-build}"; mkdir -p "$out"; out="$(cd "$out" && pwd)"
RUSTC="${RUSTC:-rustc}"; CXX="${CXX:-clang++}"
"$RUSTC" --edition=2021 -C opt-level=3 -C target-cpu=native -C codegen-units=1 -C panic=abort --crate-type staticlib --emit "link=$out/libdata.a,asm=$out/rust.s" kernels.rs
"$CXX" -std=c++17 -O3 -march=native -S kernels.cc -o "$out/cpp.s"
"$CXX" -std=c++17 -O3 -march=native -c kernels.cc -o "$out/cpp.o"
"$CXX" -std=c++17 -O3 -march=native bench.cc "$out/cpp.o" "$out/libdata.a" -ldl -lpthread -lm -o "$out/bench"
{ "$RUSTC" -vV; "$CXX" --version; lscpu | grep -E 'Model name|Thread\(s\) per core|Socket\(s\)'; } > "$out/toolchain.txt"
taskset -c "${CPU:?select permitted idle CPU}" "$out/bench" "${ROUNDS:-5}" > "$out/pmu.csv"
