# Tugas Kecil IF3130 — Sistem Paralel dan Terdistribusi

Renderer Mandelbrot untuk tugas kecil IF3130. Folder `serial/` adalah
baseline satu-thread; implementasi Open MPI, OpenMP, AVX2, dan CUDA akan
ditambahkan bersama source code masing-masing.

## Prasyarat

- C++ compiler dengan dukungan C++17
- GNU Make
- `pkg-config`
- OpenCV development package
- `clang-format` untuk format check

Secara default Makefile memakai paket OpenCV 5 yang tersedia di mesin ini.
Pada mesin yang menyediakan OpenCV 4, gunakan `OPENCV_PKG=opencv4`.

## Perintah

```bash
make help
make build
make format-check
make format
make clean
```

Build untuk OpenCV 4:

```bash
make OPENCV_PKG=opencv4 build
```

## Menjalankan baseline serial

```bash
./serial/serial <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Gunakan parameter dari `test_cases/TESTCASE.MD` dan bandingkan nilai
`Processing` dengan setiap implementasi paralel. Waktu penyimpanan JPG
dicetak terpisah sebagai `Output`.
