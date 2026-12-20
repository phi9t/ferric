#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-build/pmu-run}"; mkdir -p "$out"
out="$(cd "$out" && pwd)"
RUSTC="${RUSTC:-rustc}"; CXX="${CXX:-clang++}"
"$RUSTC" --edition=2021 -C opt-level=3 -C target-cpu=native -C codegen-units=1 -C panic=abort --crate-type staticlib --emit "link=$out/libkernels.a,asm=$out/rust.s" kernel.rs
"$CXX" -std=c++17 -O3 -march=native -S kernel.cc -o "$out/cpp.s"
"$CXX" -std=c++17 -O3 -march=native -c kernel.cc -o "$out/cpp.o"
"$CXX" -std=c++17 -O3 -march=native pmu_bench.cc "$out/cpp.o" "$out/libkernels.a" -ldl -lpthread -lm -o "$out/pmu_bench"
{ "$RUSTC" -vV; "$CXX" --version; lscpu | grep -E 'Model name|Thread\(s\) per core|Socket\(s\)'; } > "$out/toolchain.txt"
taskset -c "${CPU:?select a permitted idle CPU}" "$out/pmu_bench" "${ELEMENTS:-4000000}" "${ROUNDS:-6}" > "$out/pmu.csv"
