# Tugas Kecil IF3130 — Sistem Paralel dan Terdistribusi

Renderer himpunan Mandelbrot yang diparalelkan dengan Open MPI, OpenMP, AVX2,
dan CUDA. Program tidak membaca gambar masukan: setiap versi menghitung nilai
piksel dari parameter yang diberikan, lalu menyimpannya sebagai JPG.

## Struktur Repository

```text
src/serial/     Baseline serial
src/open-mpi/   Tugas Kecil 1 — Open MPI
src/open_mp/    Tugas Kecil 2 — OpenMP
src/avx2/       Tugas Kecil 3 — AVX2
src/cuda/       Tugas Kecil 4 — CUDA
test_cases/     Parameter test case (TESTCASE.MD)
```

Setiap folder tugas kecil memiliki `README.md` berisi laporan masing-masing.

## Prasyarat

- C++ compiler dengan dukungan C++17
- GNU Make
- `pkg-config`
- OpenCV development package
- Open MPI (`mpic++`, `mpirun`) untuk target `mpi`
- `clang-format` untuk target `format` dan `format-check`
- Docker dengan Docker Compose (untuk cluster Open MPI multi-node)

## Perintah

```bash
make help          # daftar perintah
make build         # build baseline serial
make mpi           # build versi Open MPI
make test-mpi      # bandingkan gambar serial dan Open MPI piksel demi piksel
make format-check  # cek format C++ tanpa mengubah file
make format        # format file C++ di tempat
make clean         # hapus hasil build dan keluaran serial
```

Makefile mendeteksi paket OpenCV secara otomatis: `opencv4` bila tersedia,
jika tidak `opencv5`. Untuk memaksa paket tertentu:

```bash
make OPENCV_PKG=opencv4 build
```

Kompilasi tidak memakai flag optimasi compiler (`-O1`, `-O2`, dan sejenisnya),
sesuai spesifikasi tugas.

## Menjalankan

Semua program memakai format argumen yang sama:

```bash
./src/serial/serial <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Gunakan parameter dari `test_cases/TESTCASE.MD`. Program mencetak waktu
`Processing` (komputasi Mandelbrot) dan `Output` (penyimpanan JPG) secara
terpisah ke stdout; bandingkan nilai `Processing` antara serial dan
implementasi paralel.

Cara build, menjalankan, dan menjalankan cluster Docker untuk Open MPI ada di
[`src/open-mpi/README.md`](src/open-mpi/README.md).
