#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
serial="$root/src/serial/serial"
mpi="$root/src/open-mpi/mpi"
comparator="$root/src/open-mpi/compare_images"

for executable in "$serial" "$mpi" "$comparator"; do
    if [[ ! -x "$executable" ]]; then
        printf 'Missing test executable: %s\n' "$executable" >&2
        exit 1
    fi
done

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
failures=0

run_case() {
    local label="$1"
    shift
    local serial_image="$workdir/$label-serial.jpg"

    "$serial" "$@" "$serial_image" >"$workdir/$label-serial.txt"
    for ranks in 1 2 4; do
        local mpi_image="$workdir/$label-mpi-$ranks.jpg"
        local mpi_log="$workdir/$label-mpi-$ranks.txt"

        mpirun --oversubscribe -n "$ranks" "$mpi" "$@" "$mpi_image" \
            >"$mpi_log"
        "$comparator" "$serial_image" "$mpi_image"
        grep -q '^  Processing : ' "$mpi_log"
        grep -q '^  Output     : ' "$mpi_log"
    done
}

expect_failure() {
    local label="$1"
    local expected_error="$2"
    shift 2
    local log="$workdir/$label.txt"

    if mpirun --oversubscribe -n 4 "$mpi" "$@" >"$log" 2>&1; then
        printf '%s unexpectedly succeeded.\n' "$label" >&2
        failures=1
    fi
    if ! grep -Fq "$expected_error" "$log"; then
        printf '%s did not report: %s\n' "$label" "$expected_error" >&2
        failures=1
    fi
    if grep -q 'Mandelbrot Fractal Rendering' "$log"; then
        printf '%s printed a success summary.\n' "$label" >&2
        failures=1
    fi
}

run_case non_divisible_height 17 5 64 -0.75 0.1 0.1
run_case ranks_greater_than_rows 11 3 64 -0.75 0.1 0.1
expect_failure malformed_numeric 'Error: invalid numeric input.' nope 5 64 -0.75 0.1 \
    0.1 "$workdir/invalid.jpg"
expect_failure unwritable_output 'Error: failed to write JPG.' 17 5 64 -0.75 0.1 \
    0.1 "$workdir/missing/output.jpg"

if ((failures)); then
    exit 1
fi

printf 'MPI decoded-pixel comparisons passed.\n'
