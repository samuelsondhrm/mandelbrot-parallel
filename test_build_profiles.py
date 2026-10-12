#!/usr/bin/env python3
import subprocess


def dry_run(*targets):
    return subprocess.run(
        ["make", "-Bn", *targets], text=True, capture_output=True, check=True
    ).stdout


serial_o3 = dry_run("build-o3")
assert "-O3" in serial_o3 and "-o src/serial/serial-o3" in serial_o3
cuda = dry_run("cuda")
assert "-O3" in cuda and "--fmad=false" in cuda
cuda_targets = dry_run("test-cuda", "benchmark-cuda")
assert "serial-o3" in cuda_targets

print("CUDA -O3 build profile and test targets passed.")
