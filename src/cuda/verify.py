#!/usr/bin/env python3
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cuda import official_cases

FIELDS = [
    "case", "runs", "serial_processing_median_ms", "serial_output_median_ms",
    "serial_total_median_ms", "cuda_processing_median_ms", "cuda_output_median_ms",
    "cuda_total_median_ms", "cuda_alloc_median_ms", "cuda_kernel_median_ms",
    "cuda_memcpy_median_ms", "cuda_free_median_ms", "processing_speedup",
    "identical_pairs",
]
ROOT = Path(__file__).resolve().parents[2]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(directory):
    directory = Path(directory)
    rows = list(csv.DictReader((directory / "measurements.csv").open()))
    check(len(rows) == 21, f"expected 21 raw rows, got {len(rows)}")
    cases = list(dict.fromkeys(row["case"] for row in rows))
    expected_cases = [case for case, _ in official_cases()]
    check(cases == expected_cases,
          f"expected official cases {expected_cases}, got {cases}")
    medians = []
    timing_fields = [field for field in rows[0] if field.endswith("_ms")]
    for case in cases:
        samples = [row for row in rows if row["case"] == case]
        check([int(row["run"]) for row in samples] == [1, 2, 3], f"{case}: run ids")
        case_medians = {field: statistics.median(int(row[field]) for row in samples)
                        for field in timing_fields}
        identical = 0
        for row in samples:
            run = row["run"]
            prefix = directory / "CUDA" / f"{case}_{run}"
            check(row["identical"] == "True", f"{case} run {run}: CSV comparison failed")
            check((prefix.with_suffix(".comparison.txt")).read_text().startswith("status=IDENTICAL\n"),
                  f"{case} run {run}: comparison record")
            compared = subprocess.run([
                str(ROOT / "src/open-mpi/compare_images"),
                str(directory / "Serial" / f"{case}_{run}.jpg"), str(prefix.with_suffix(".jpg")),
            ], capture_output=True, text=True, check=False)
            check(compared.returncode == 0, f"{case} run {run}: pixel comparator failed: {compared.stderr}")
            for folder in ("Serial", "CUDA"):
                stem = directory / folder / f"{case}_{run}"
                for suffix in (".jpg", ".txt", ".stderr.txt"):
                    check(stem.with_suffix(suffix).is_file(), f"missing {stem.with_suffix(suffix)}")
                text = stem.with_suffix(".txt").read_text()
                for label in ("Processing", "Output") + (("Alloc", "Kernel", "Memcpy", "Free") if folder == "CUDA" else ()):
                    match = re.search(rf"^\s*{label}\s*:\s*(\d+)$", text, re.MULTILINE)
                    check(match is not None, f"{folder} {case} run {run}: missing {label}")
                    column = {("Serial", "Processing"): "serial_processing_ms",
                              ("Serial", "Output"): "serial_output_ms",
                              ("CUDA", "Processing"): "cuda_processing_ms",
                              ("CUDA", "Output"): "cuda_output_ms",
                              ("CUDA", "Alloc"): "cuda_alloc_ms",
                              ("CUDA", "Kernel"): "cuda_kernel_ms",
                              ("CUDA", "Memcpy"): "cuda_memcpy_ms",
                              ("CUDA", "Free"): "cuda_free_ms"}[(folder, label)]
                    check(int(match.group(1)) == int(row[column]), f"{case} run {run}: {label} differs")
            identical += 1
        serial = case_medians["serial_processing_ms"]
        cuda = case_medians["cuda_processing_ms"]
        medians.append({
            "case": case, "runs": "3",
            "serial_processing_median_ms": str(serial),
            "serial_output_median_ms": str(case_medians["serial_output_ms"]),
            "serial_total_median_ms": str(serial + case_medians["serial_output_ms"]),
            "cuda_processing_median_ms": str(cuda),
            "cuda_output_median_ms": str(case_medians["cuda_output_ms"]),
            "cuda_total_median_ms": str(cuda + case_medians["cuda_output_ms"]),
            "cuda_alloc_median_ms": str(case_medians["cuda_alloc_ms"]),
            "cuda_kernel_median_ms": str(case_medians["cuda_kernel_ms"]),
            "cuda_memcpy_median_ms": str(case_medians["cuda_memcpy_ms"]),
            "cuda_free_median_ms": str(case_medians["cuda_free_ms"]),
            "processing_speedup": f"{serial / cuda:.2f}",
            "identical_pairs": str(identical),
        })
    summary = (directory / "summary.md").read_text()
    for row in medians:
        values = (f"| {row['case']} | {row['serial_processing_median_ms']} | "
                  f"{row['cuda_processing_median_ms']} | {row['processing_speedup']}x | "
                  f"{row['cuda_alloc_median_ms']} | {row['cuda_kernel_median_ms']} | "
                  f"{row['cuda_memcpy_median_ms']} | {row['cuda_free_median_ms']} | identik |")
        check(values in summary, f"summary.md disagrees with raw measurements: {row['case']}")
    summary_csv = list(csv.DictReader((directory / "summary.csv").open()))
    check(list(summary_csv[0]) == FIELDS if summary_csv else False,
          "summary.csv fields differ")
    check(summary_csv == medians, "summary.csv validation failed")
    environment = (directory / "environment.txt").read_text()
    build = (directory / "build.txt").read_text()
    check("SHA256 src/serial/serial.cpp:" in environment and
          "SHA256 src/cuda/cuda.cu:" in environment, "source hashes missing")
    commands = build.splitlines()
    serial_build = next((line for line in commands
                         if "serial.cpp" in line and "-o src/serial/serial-o3" in line), "")
    cuda_build = next((line for line in commands
                       if "cuda.cu" in line and "-o src/cuda/cuda" in line), "")
    check(serial_build.startswith("g++ ") and "-O3" in serial_build,
          "serial.cpp build is not g++ -O3")
    check(cuda_build.startswith("nvcc ") and "-O3" in cuda_build and
          "--fmad=false" in cuda_build,
          "cuda.cu build is not nvcc -O3 --fmad=false")
    print(f"PASS {directory}: {len(rows)} raw samples, {len(medians)} cases, 21/21 exact JPG pairs")


if __name__ == "__main__":
    try:
        verify(sys.argv[1])
    except (IndexError, OSError, ValueError) as error:
        raise SystemExit(str(error))
