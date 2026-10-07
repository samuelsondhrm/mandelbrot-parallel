#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
serial="$root/src/serial/serial"
avx2="$root/src/avx2/avx2"
comparator="$root/src/open-mpi/compare_images"

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

run_case() {
    local label="$1"
    shift
    "$serial" "$@" "$workdir/$label-serial.jpg" >"$workdir/$label-serial.txt"
    "$avx2" "$@" "$workdir/$label-avx2.jpg" >"$workdir/$label-avx2.txt"
    "$comparator" "$workdir/$label-serial.jpg" "$workdir/$label-avx2.jpg"
    grep -q '^  Processing : ' "$workdir/$label-avx2.txt"
    grep -q '^  Output     : ' "$workdir/$label-avx2.txt"
}

expect_failure() {
    local label="$1" expected="$2"
    shift 2
    if "$avx2" "$@" >"$workdir/$label.txt" 2>&1; then
        printf '%s unexpectedly succeeded.\n' "$label" >&2
        exit 1
    fi
    grep -Fq "$expected" "$workdir/$label.txt"
    if grep -q 'Mandelbrot Fractal Rendering' "$workdir/$label.txt"; then
        printf '%s printed a success summary.\n' "$label" >&2
        exit 1
    fi
}

# Widths 1-9 cover the scalar-only path, full four-lane batches, and every
# scalar remainder length (1-3 pixels) after the vector loop.
for width in 1 2 3 4 5 6 7 8 9; do
    run_case "width_$width" "$width" 5 256 -0.75 0.1 1.5
done
run_case odd_height 17 5 64 -0.75 0.1 0.1
run_case iteration_one 33 9 1 -0.5 0.0 2.0
run_case iteration_two 33 9 2 -0.5 0.0 2.0
run_case interior 64 64 5000 0.0 0.0 0.5
run_case exterior 64 64 500 1.0 0.0 0.5
run_case mixed_bulb 67 41 2000 -1.0 0.0 0.6
run_case deep_zoom 63 47 3000 -0.7436438870371587 0.13182590420531197 0.00000001
run_case sprint 1024 1024 1000 -0.75 0.1 0.1
expect_failure malformed_numeric 'Error: invalid numeric input.' nope 5 64 -0.75 0.1 \
    0.1 "$workdir/invalid.jpg"
expect_failure out_of_range 'Error: parameters out of range' 17 5 64 -0.75 0.1 \
    3.0 "$workdir/invalid.jpg"
expect_failure unwritable_output 'Error: failed to write JPG.' 17 5 64 -0.75 0.1 \
    0.1 "$workdir/missing/output.jpg"

printf 'AVX2 decoded-pixel comparisons passed.\n'
