import datetime
import hashlib
import pathlib
import statistics
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[4]
OUT = pathlib.Path(__file__).resolve().parent
CASES = [
    ("v1_sprint", 1024, 1024, 1000, "-0.75", "0.1", "0.1"),
    ("v2_resolution", 8192, 8192, 500, "1.0", "0.0", "0.5"),
    ("v3_abyss", 2160, 2160, 50000, "0.0", "0.0", "0.5"),
    ("v4_chaos", 2160, 2160, 15000, "-0.7436438870371587", "0.13182590420531197", "0.0000000005"),
    ("v5_needle", 4096, 4096, 20000, "0.275", "0.0", "0.005"),
    ("v6_denormal", 2160, 2160, 30000, "-0.7436438870371587", "0.13182590420531197", "0.00000001"),
    ("v7_universal", 8192, 8192, 20000, "-0.088", "0.654", "0.001"),
]


def run(command, stdout_path, stderr_path):
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, check=True)


def values(log):
    text = log.read_text()
    return tuple(int(line.split(":", 1)[1]) for line in text.splitlines()
                 if line.startswith(("  Processing :", "  Output     :")))


def main():
    if (OUT / "run-info.txt").exists():
        raise SystemExit(f"Refusing to overwrite completed run: {OUT}; copy this runner into a fresh sibling run directory.")
    metadata = [f"Run started: {datetime.datetime.now().astimezone().isoformat()}",
                "Execution order: serial then MPI ranks 2,4,8, repetitions 1..3; no concurrent benchmarks",
                "MPI command: mpirun --bind-to none --oversubscribe -n <ranks> <mpi> ...",
                "Oversubscription: enabled to allow 8 ranks on this host; binding disabled (rank placement not pinned)",
                f"Serial SHA256: {hashlib.sha256((ROOT/'src/serial/serial').read_bytes()).hexdigest()}",
                f"MPI SHA256: {hashlib.sha256((ROOT/'src/open-mpi/mpi').read_bytes()).hexdigest()}",
                f"Comparator SHA256: {hashlib.sha256((ROOT/'src/open-mpi/compare_images').read_bytes()).hexdigest()}"]
    (OUT / "run-info.txt").write_text("\n".join(metadata) + "\n")
    records = {}
    for label, *params in CASES:
        records[label] = {"serial": [], 2: [], 4: [], 8: []}
        for rep in range(1, 4):
            case_dir = OUT / label / f"rep-{rep}"
            case_dir.mkdir(parents=True, exist_ok=True)
            args = [str(x) for x in params]
            stem = f"{label}-rep{rep}"
            serial_img = case_dir / f"{stem}-serial.jpg"
            serial_log = case_dir / f"{stem}-serial.stdout.txt"
            run([str(ROOT / "src/serial/serial"), *args, str(serial_img)],
                serial_log, case_dir / f"{stem}-serial.stderr.txt")
            records[label]["serial"].append(values(serial_log))
            for ranks in (2, 4, 8):
                mpi_img = case_dir / f"{stem}-mpi{ranks}.jpg"
                mpi_log = case_dir / f"{stem}-mpi{ranks}.stdout.txt"
                run(["mpirun", "--bind-to", "none", "--oversubscribe", "-n",
                     str(ranks), str(ROOT / "src/open-mpi/mpi"), *args, str(mpi_img)],
                    mpi_log, case_dir / f"{stem}-mpi{ranks}.stderr.txt")
                subprocess.run([str(ROOT / "src/open-mpi/compare_images"),
                                str(serial_img), str(mpi_img)], cwd=ROOT, check=True)
                records[label][ranks].append(values(mpi_log))
            print(f"completed {label} repetition {rep}", flush=True)
    with (OUT / "summary.tsv").open("w") as f:
        f.write("case\tserial_processing_ms_median\tserial_output_ms_median\tranks\tmpi_processing_ms_median\tmpi_output_ms_median\tspeedup\tefficiency_percent\n")
        for label, *_ in CASES:
            serial_processing = statistics.median(x[0] for x in records[label]["serial"])
            serial_output = statistics.median(x[1] for x in records[label]["serial"])
            for ranks in (2, 4, 8):
                processing = statistics.median(x[0] for x in records[label][ranks])
                output = statistics.median(x[1] for x in records[label][ranks])
                speedup = serial_processing / processing if processing else float("inf")
                f.write(f"{label}\t{serial_processing}\t{serial_output}\t{ranks}\t{processing}\t{output}\t{speedup:.6f}\t{speedup/ranks*100:.4f}\n")
    print(f"Run completed: {datetime.datetime.now().astimezone().isoformat()}", flush=True)


if __name__ == "__main__":
    main()
