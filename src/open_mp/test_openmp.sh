#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
serial="$root/src/serial/serial"
openmp="$root/src/open_mp/mp"
comparator="$root/src/open-mpi/compare_images"

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

run_case() {
    local label="$1"
    shift
    "$serial" "$@" "$workdir/$label-serial.jpg" >"$workdir/$label-serial.txt"
    for threads in 1 2 4; do
        OMP_NUM_THREADS="$threads" "$openmp" "$@" \
            "$workdir/$label-openmp-$threads.jpg" >"$workdir/$label-openmp-$threads.txt"
        "$comparator" "$workdir/$label-serial.jpg" "$workdir/$label-openmp-$threads.jpg"
        grep -q '^  Processing : ' "$workdir/$label-openmp-$threads.txt"
        grep -q '^  Output     : ' "$workdir/$label-openmp-$threads.txt"
    done
}

expect_failure() {
    local label="$1" expected="$2"
    shift 2
    if OMP_NUM_THREADS=4 "$openmp" "$@" >"$workdir/$label.txt" 2>&1; then
        printf '%s unexpectedly succeeded.\n' "$label" >&2
        exit 1
    fi
    grep -Fq "$expected" "$workdir/$label.txt"
    if grep -q 'Mandelbrot Fractal Rendering' "$workdir/$label.txt"; then
        printf '%s printed a success summary.\n' "$label" >&2
        exit 1
    fi
}

run_case odd_height 17 5 64 -0.75 0.1 0.1
run_case sprint 1024 1024 1000 -0.75 0.1 0.1
expect_failure malformed_numeric 'Error: invalid numeric input.' nope 5 64 -0.75 0.1 \
    0.1 "$workdir/invalid.jpg"
expect_failure unwritable_output 'Error: failed to write JPG.' 17 5 64 -0.75 0.1 \
    0.1 "$workdir/missing/output.jpg"

printf 'OpenMP decoded-pixel comparisons passed.\n'
