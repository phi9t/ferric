#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out="${1:-build}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
CXX="${CXX:-c++}"
RUSTC="${RUSTC:-rustc}"
# Native CPU target; no fast-math or overflow semantic change. Separate TUs
# preserve the same non-inlined C ABI call in the common harness.
rust_flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C codegen-units=1 -C panic=abort)
cpp_flags=(-std=c++17 -O3 -march=native -DNDEBUG)
if [[ "$(uname -m)" == arm64 || "$(uname -m)" == aarch64 ]]; then cpp_flags=(-std=c++17 -O3 -mcpu=native -DNDEBUG); fi
if [[ "$(uname)" == Darwin ]]; then libs=(-framework Security -framework CoreFoundation -liconv -lSystem); else libs=(-ldl -lpthread -lm); fi
"$RUSTC" "${rust_flags[@]}" --crate-type staticlib --emit "link=$out/libkernels.a,asm=$out/rust.s" kernel.rs
"$CXX" "${cpp_flags[@]}" -S kernel.cc -o "$out/cpp.s"
"$CXX" "${cpp_flags[@]}" -c kernel.cc -o "$out/cpp.o"
"$CXX" "${cpp_flags[@]}" bench.cc "$out/cpp.o" "$out/libkernels.a" "${libs[@]}" -o "$out/bench"
{ uname -srm; "$RUSTC" -vV; "$CXX" --version; printf "rust flags: %s\n" "${rust_flags[*]}"; printf "c++ flags: %s\n" "${cpp_flags[*]}"; } > "$out/toolchain.txt"
if [[ -n "${CPU:-}" ]]; then runner=(taskset -c "$CPU"); else runner=(); fi
if [[ "${BUILD_ONLY:-0}" == 1 ]]; then exit 0; fi
"${runner[@]}" "$out/bench" > "$out/timings.csv"
if [[ "${PERF:-1}" == 1 ]] && command -v perf >/dev/null 2>&1; then
    # Keep failure receipts; unsupported hardware events are not zero counts.
    for k in 0 1 2; do
        for d in 0 3 4; do
            perf stat -x, -e cycles,instructions,branches,branch-misses,cache-misses,task-clock,context-switches,cpu-migrations \
              -o "$out/perf-$k-$d.csv" -- "${runner[@]}" "$out/bench" counter "$k" 1000 "$d" 100000000 \
              > "$out/counter-$k-$d.csv" 2>"$out/perf-$k-$d.err" || true
        done
    done
fi
