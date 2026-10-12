#!/usr/bin/env python3
"""Tes CUDA terhadap serial. Benchmark menyimpan semua gambar dan log."""

import argparse
import csv
import hashlib
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERIAL = ROOT / "src/serial/serial-o3"
CUDA = ROOT / "src/cuda/cuda"
COMPARE = ROOT / "src/open-mpi/compare_images"


def render(program, params, image):
    command = [str(program), *map(str, params), str(image)]
    result = subprocess.run(command, capture_output=True, text=True)
    image.with_suffix(".txt").write_text(result.stdout)
    image.with_suffix(".stderr.txt").write_text(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Gagal: {shlex.join(command)}\n{result.stderr}")
    times = {}
    for label in ("Processing", "Output"):
        match = re.search(rf"^\s*{label}\s*:\s*(\d+)$", result.stdout, re.MULTILINE)
        if not match:
            raise RuntimeError(f"Waktu {label} tidak ditemukan: {image}")
        times[label] = int(match.group(1))
    # Rincian hanya dicetak oleh CUDA; serial tidak memilikinya.
    for label in ("Alloc", "Kernel", "Memcpy", "Free"):
        match = re.search(rf"^\s*{label}\s*:\s*(\d+)$", result.stdout, re.MULTILINE)
        if program == CUDA and not match:
            raise RuntimeError(f"Waktu CUDA {label} tidak ditemukan: {image}")
        times[label] = int(match.group(1)) if match else ""
    return times


def compare(serial_image, cuda_image):
    result = subprocess.run(
        [str(COMPARE), str(serial_image), str(cuda_image)],
        capture_output=True, text=True,
    )
    return result.returncode == 0, result.stderr.strip()


def record_comparison(path, identical, detail):
    path.write_text(
        f"status={'IDENTICAL' if identical else 'DIFFERENT'}\n{detail}\n"
    )


def expect_failure(params, directory, message):
    result = subprocess.run(
        [str(CUDA), *map(str, params), str(directory / "invalid.jpg")],
        capture_output=True, text=True,
    )
    if result.returncode == 0 or message not in result.stderr:
        raise RuntimeError(f"Input invalid tidak ditolak dengan benar: {params}")
    if "Program Type" in result.stdout:
        raise RuntimeError("Program mencetak ringkasan sukses setelah gagal")


def quick_tests(directory):
    # Ukuran bukan kelipatan 32x8 menguji thread di luar batas gambar.
    cases = [
        ("one_pixel", [1, 1, 1, 0, 0, 0.5]),
        ("partial_block", [17, 5, 64, -0.75, 0.1, 0.1]),
        ("multiple_blocks", [65, 19, 1000, -0.75, 0.1, 0.1]),
        ("interior", [33, 9, 100, 0, 0, 0.5]),
        ("escape", [35, 11, 100, 1, 0, 0.5]),
        ("last_iteration", [37, 13, 2, -0.75, 0.1, 2.25]),
        ("deep_zoom", [65, 33, 15000, -0.7436438870371587,
                       0.13182590420531197, 0.0000000005]),
        ("sprint", [1024, 1024, 1000, -0.75, 0.1, 0.1]),
    ]
    failures = []
    for label, params in cases:
        # PNG tidak lossy: selisih warna kecil tidak tertutup kompresi JPG.
        serial_image = directory / f"{label}-serial.png"
        cuda_image = directory / f"{label}-cuda.png"
        render(SERIAL, params, serial_image)
        render(CUDA, params, cuda_image)
        identical, detail = compare(serial_image, cuda_image)
        print(f"{'PASS' if identical else 'FAIL'} {label}: {detail}", flush=True)
        if not identical:
            failures.append(label)

    for params, message in [
        (["nope", 5, 64, 0, 0, 0.5], "invalid numeric input"),
        (["17px", 5, 64, 0, 0, 0.5], "invalid numeric input"),
        ([17, 5, 64, "0tail", 0, 0.5], "invalid numeric input"),
        ([17, 5, 64, 0, 0, "0.5tail"], "invalid numeric input"),
        ([2147483647, 2147483647, 1, 0, 0, 0.5], "image dimensions overflow"),
        ([17, 5, 64, "nan", 0, 0.5], "parameters out of range"),
        ([17, 5, 64, 0, "inf", 0.5], "parameters out of range"),
        ([0, 5, 64, 0, 0, 0.5], "parameters out of range"),
        ([17, 5, 0, 0, 0, 0.5], "parameters out of range"),
        ([17, 5, 64, 3, 0, 0.5], "parameters out of range"),
        ([17, 5, 64, 0, 0, 0], "parameters out of range"),
        ([17, 5, 64, 0, 0, 3], "parameters out of range"),
    ]:
        expect_failure(params, directory, message)
    expect_failure([17, 5, 64, 0, 0, 0.5], directory / "missing",
                   "failed to write JPG")
    extra = subprocess.run(
        [str(CUDA), "17", "5", "64", "0", "0", "0.5", str(directory / "extra.jpg"), "unexpected"],
        capture_output=True, text=True,
    )
    if extra.returncode == 0:
        raise RuntimeError("Argumen CLI tambahan tidak ditolak")
    print("PASS validasi input dan kegagalan output", flush=True)
    if failures:
        raise RuntimeError("Piksel berbeda pada: " + ", ".join(failures))


def official_cases():
    cases = []
    for line in (ROOT / "test_cases/TESTCASE.MD").read_text().splitlines():
        columns = [column.strip() for column in line.split("|")[1:-1]]
        if len(columns) == 9 and columns[0].isdigit():
            cases.append((Path(columns[8]).stem, columns[2:8]))
    if len(cases) != 7:
        raise RuntimeError("Harus ada tujuh test case resmi dalam TESTCASE.MD")
    return cases


def record_environment(directory):
    lines = ["Tanggal: " + datetime.now().isoformat(),
             "Processing = alokasi + kernel + transfer GPU->CPU + free.",
             "Inisialisasi context CUDA (cudaFree(0)) dilakukan sebelum timer.",
             "Kernel dan Memcpy dicetak terpisah di log stdout tiap run."]
    for command in (["uname", "-a"], ["lscpu"], ["free", "-h"],
                    ["nvidia-smi"], ["nvcc", "--version"], ["g++", "--version"],
                    ["pkg-config", "--modversion", "opencv4"],
                    ["pkg-config", "--modversion", "opencv5"]):
        lines.append("\n$ " + shlex.join(command))
        try:
            result = subprocess.run(command, capture_output=True, text=True)
            lines.append(result.stdout + result.stderr)
        except OSError as error:
            lines.append(str(error))
    for relative in ("src/serial/serial.cpp", "src/cuda/cuda.cu",
                     "src/cuda/test_cuda.py", "Makefile"):
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        lines.append(f"SHA256 {relative}: {digest}")
    (directory / "environment.txt").write_text("\n".join(lines))


def benchmark(directory, repeats):
    for folder in ("Serial", "CUDA"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    record_environment(directory)
    rows = []
    failures = []
    # Tulis baris setelah setiap pengukuran agar hasil parsial tetap tersimpan.
    with (directory / "measurements.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "run", "serial_processing_ms", "serial_output_ms",
                         "cuda_processing_ms", "cuda_alloc_ms", "cuda_kernel_ms", "cuda_memcpy_ms",
                         "cuda_free_ms",
                         "cuda_output_ms", "identical"])
        for label, params in official_cases():
            serial_times, cuda_times, cuda_components = [], [], []
            all_identical = True
            for run in range(1, repeats + 1):
                serial_image = directory / "Serial" / f"{label}_{run}.jpg"
                cuda_image = directory / "CUDA" / f"{label}_{run}.jpg"
                # Bergantian urutan untuk mengurangi bias urutan eksekusi.
                if run % 2:
                    serial = render(SERIAL, params, serial_image)
                    cuda = render(CUDA, params, cuda_image)
                else:
                    cuda = render(CUDA, params, cuda_image)
                    serial = render(SERIAL, params, serial_image)
                identical, detail = compare(serial_image, cuda_image)
                record_comparison(cuda_image.with_suffix(".comparison.txt"), identical, detail)
                all_identical = all_identical and identical
                writer.writerow([label, run, serial["Processing"], serial["Output"],
                                  cuda["Processing"], cuda["Alloc"], cuda["Kernel"], cuda["Memcpy"],
                                  cuda["Free"],
                                  cuda["Output"], identical])
                file.flush()
                serial_times.append(serial["Processing"])
                cuda_times.append(cuda["Processing"])
                cuda_components.append(cuda)
                print(f"{label} run {run}: serial={serial['Processing']} ms, "
                      f"CUDA={cuda['Processing']} ms, identik={identical} {detail}",
                      flush=True)
            serial_ms = statistics.median(serial_times)
            cuda_ms = statistics.median(cuda_times)
            speedup = f"{serial_ms / cuda_ms:.2f}x" if cuda_ms else "n/a"
            components = {
                name: statistics.median(sample[name] for sample in cuda_components)
                for name in ("Alloc", "Kernel", "Memcpy", "Free")
            }
            rows.append(f"| {label} | {serial_ms} | {cuda_ms} | {speedup} | "
                        f"{components['Alloc']} | {components['Kernel']} | "
                        f"{components['Memcpy']} | {components['Free']} | "
                        f"{'identik' if all_identical else 'BERBEDA'} |")
            if not all_identical:
                failures.append(label)
    report = [f"# Hasil CUDA ({repeats} pengukuran per kasus)", "",
              "End-to-end Processing speedup; serial and CUDA are both -O3.",
              "Kernel reports the parallel kernel stage separately from allocation/copy/free overhead.",
              "", "| Kasus | Serial Processing (ms) | CUDA Processing (ms) | Processing speedup | Alloc (ms) | Kernel (ms) | Memcpy (ms) | Free (ms) | Piksel JPG |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|", *rows]
    (directory / "summary.md").write_text("\n".join(report) + "\n")
    print("\n".join(report), flush=True)
    if failures:
        raise RuntimeError("Hasil tersimpan, tetapi piksel berbeda: " + ", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats harus minimal 1")
    build = subprocess.run(
        ["make", "-B", "build-o3", "cuda", "src/open-mpi/compare_images"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    print(build.stdout, end="")
    print(build.stderr, end="", file=sys.stderr)
    if build.returncode:
        raise RuntimeError("CUDA benchmark profile rebuild failed")
    for program in (SERIAL, CUDA, COMPARE):
        if not program.is_file():
            parser.error(f"Binary belum tersedia setelah build: {program}")
    if args.benchmark:
        directory = args.output or ROOT / "src/cuda/output" / datetime.now().strftime("run-%Y%m%d-%H%M%S")
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "build.txt").write_text(build.stdout + build.stderr)
        print(f"Output: {directory}", flush=True)
        benchmark(directory, args.repeats)
    else:
        with tempfile.TemporaryDirectory(prefix="test-cuda-") as temporary:
            quick_tests(Path(temporary))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        raise SystemExit(str(error))
