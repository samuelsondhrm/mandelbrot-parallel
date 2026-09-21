# Tugas Kecil IF3130 — Sistem Paralel dan Terdistribusi

Renderer Mandelbrot untuk tugas kecil IF3130. Folder `src/serial/` adalah
baseline satu-thread dan `src/open-mpi/` berisi implementasi Open MPI.
Implementasi OpenMP, AVX2, dan CUDA akan ditambahkan bersama source code
masing-masing.

## Prasyarat

- C++ compiler dengan dukungan C++17
- GNU Make
- `pkg-config`
- OpenCV development package
- Open MPI (`mpic++`, `mpirun`) untuk target `mpi`
- `clang-format` untuk format check

Makefile mendeteksi paket OpenCV secara otomatis: `opencv4` bila tersedia,
jika tidak `opencv5`. Untuk memaksa paket tertentu, gunakan
`OPENCV_PKG=<nama-paket>`.

## Perintah

```bash
make help
make build
make mpi
make test-mpi
make format-check
make format
make clean
```

Build dengan paket OpenCV tertentu:

```bash
make OPENCV_PKG=opencv4 build
```

## Menjalankan baseline serial

```bash
./src/serial/serial <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Gunakan parameter dari `test_cases/TESTCASE.MD` dan bandingkan nilai
`Processing` dengan setiap implementasi paralel. Waktu penyimpanan JPG
dicetak terpisah sebagai `Output`.
