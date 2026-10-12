import ast
import csv
import pathlib
import re
import statistics
import subprocess
import sys

RUN = pathlib.Path(__file__).resolve().parent
ROOT = RUN.parents[3]
README = ROOT / "src/open-mpi/README.md"
SUMMARY = RUN / "summary.tsv"
COMPARATOR = ROOT / "src/open-mpi/compare_images"


def official_cases():
    cases = []
    for line in (ROOT / "test_cases/TESTCASE.MD").read_text().splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 9 or not cells[1].isdigit():
            continue
        number, label = int(cells[1]), cells[2]
        cases.append((f"v{number}_{label}", int(cells[3]), int(cells[4]),
                      int(cells[5]), float(cells[6]), float(cells[7]),
                      float(cells[8])))
    return cases


def runner_cases():
    tree = ast.parse((RUN / "run.py").read_text())
    assignment = next(node for node in tree.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "CASES"
                              for target in node.targets))
    return [(name, int(w), int(h), int(k), float(real), float(imag), float(width))
            for name, w, h, k, real, imag, width in ast.literal_eval(assignment.value)]


def timings(path):
    lines = path.read_text().splitlines()
    result = {}
    for key, prefix in (("processing", "  Processing :"), ("output", "  Output     :")):
        matches = [line.split(":", 1)[1].strip() for line in lines
                   if line.startswith(prefix)]
        assert len(matches) == 1, f"{path}: expected one {key} field"
        result[key] = int(matches[0])
    return result


def main():
    assert runner_cases() == official_cases(), "runner CASES differ from TESTCASE.MD"
    guarded = subprocess.run([sys.executable, str(RUN / "run.py")], cwd=ROOT,
                             capture_output=True, text=True, check=False)
    assert guarded.returncode != 0 and "Refusing to overwrite completed run" in guarded.stderr, \
        "benchmark runner did not refuse to reuse completed run directory"
    cases = [case[0] for case in official_cases()]
    raw = {}
    image_count = 0
    for label in cases:
        for rep in range(1, 4):
            folder = RUN / label / f"rep-{rep}"
            stem = f"{label}-rep{rep}"
            serial_log = folder / f"{stem}-serial.stdout.txt"
            serial_image = folder / f"{stem}-serial.jpg"
            assert serial_log.is_file() and serial_image.is_file()
            assert (folder / f"{stem}-serial.stderr.txt").is_file()
            raw[label, rep, "serial"] = timings(serial_log)
            image_count += 1
            for ranks in (2, 4, 8):
                mpi_log = folder / f"{stem}-mpi{ranks}.stdout.txt"
                mpi_image = folder / f"{stem}-mpi{ranks}.jpg"
                assert mpi_log.is_file() and mpi_image.is_file()
                assert (folder / f"{stem}-mpi{ranks}.stderr.txt").is_file()
                raw[label, rep, ranks] = timings(mpi_log)
                subprocess.run([str(COMPARATOR), str(serial_image), str(mpi_image)],
                               check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
                image_count += 1

    rows = list(csv.DictReader(SUMMARY.open(), delimiter="\t"))
    assert len(rows) == 21, f"expected 21 aggregate rows, found {len(rows)}"
    assert {(row["case"], int(row["ranks"])) for row in rows} == {
        (case, ranks) for case in cases for ranks in (2, 4, 8)}
    for row in rows:
        label, ranks = row["case"], int(row["ranks"])
        serial = [raw[label, rep, "serial"] for rep in range(1, 4)]
        mpi = [raw[label, rep, ranks] for rep in range(1, 4)]
        sproc = statistics.median(item["processing"] for item in serial)
        sout = statistics.median(item["output"] for item in serial)
        mproc = statistics.median(item["processing"] for item in mpi)
        mout = statistics.median(item["output"] for item in mpi)
        assert (float(row["serial_processing_ms_median"]) == sproc
                and float(row["serial_output_ms_median"]) == sout
                and float(row["mpi_processing_ms_median"]) == mproc
                and float(row["mpi_output_ms_median"]) == mout)
        speedup = sproc / mproc
        assert abs(float(row["speedup"]) - speedup) < 0.000001
        assert abs(float(row["efficiency_percent"]) - speedup / ranks * 100) < 0.0001

    readme = README.read_text()
    links = re.findall(r"!\[[^]]*\]\(([^)]+\.jpg)\)", readme)
    assert links and all((README.parent / link).is_file() for link in links), \
        "README contains a broken image link"
    assert image_count == 84
    print(f"PASS: {len(cases)} official cases match TESTCASE.MD")
    print(f"PASS: {image_count} images present; {len(rows)} summary rows match all 84 raw timing logs")
    print("PASS: all 63 serial/MPI decoded-pixel comparisons are identical")
    print(f"PASS: {len(links)} README image links resolve")
    print("PASS: benchmark runner refuses to overwrite this completed run")


if __name__ == "__main__":
    main()
