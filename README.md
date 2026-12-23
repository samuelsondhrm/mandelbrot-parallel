# Parallel Mandelbrot Renderer

Renders the Mandelbrot set in five versions (serial, OpenMP, Open MPI, AVX2, and CUDA) to compare ways of splitting the same work.

<p align="center"><img src="docs/architecture.svg" alt="How the serial, Open MPI, OpenMP, AVX2 and CUDA versions split the pixels and produce the same JPG image" width="860"></p>

<p align="center"><img src="docs/render.jpg" alt="Mandelbrot set detail rendered by the OpenMP version" width="860"></p>

The image above is a real output of the OpenMP version: `./src/open_mp/mp 1720 860 1000 0.2925 0.0149 0.012 render.jpg`

Course project for IF3130 Parallel and Distributed Systems, ITB.

Renderer himpunan Mandelbrot yang diparalelkan dengan Open MPI, OpenMP, AVX2,
dan CUDA. Program tidak membaca gambar masukan: setiap versi menghitung nilai
piksel dari parameter yang diberikan, lalu menyimpannya sebagai JPG.

**Kelompok PanitiaLapanganZonaK1 (K01)**

| Nama                    | NIM      |
|-------------------------|----------|
| Arghawisesa Dwinanda A  | 13524100 |
| Samuelson Dharmawan T   | 13524001 |
| Neswa Eka Anggara       | 13524136 |
| Nicholas Wise Saragih S | 13524037 |

## Status Pengerjaan

| # | Framework | Folder          | Tag       | Deadline           | Status          |
|---|-----------|-----------------|-----------|--------------------|-----------------|
| 1 | Open MPI  | `src/open-mpi/` | `tucil-1` | 21 September 2026  | **Selesai**     |
| 2 | OpenMP    | `src/open_mp/`  | `tucil-2` | 28 September 2026  | **Selesai**     |
| 3 | AVX2      | `src/avx2/`     | `tucil-3` | 7 Oktober 2026     | **Selesai** |
| 4 | CUDA      | `src/cuda/`     | `tucil-4` | 12 Oktober 2026    | **Selesai** |

Baseline serial ada di `src/serial/` dan dipakai sebagai pembanding oleh semua
tugas kecil.

### Tugas Kecil 1 — Open MPI (selesai)

- Implementasi: `src/open-mpi/mpi.cpp`
- Laporan lengkap: [`src/open-mpi/README.md`](src/open-mpi/README.md)
- Strategi: pembagian baris kontigu antar-rank, hasil dikumpulkan dengan
  `MPI_Gatherv`, penulisan JPG hanya oleh rank 0, tanpa multithreading.
- Hasil verifikasi ulang (12 Oktober 2026): 63 pasangan gambar resmi (7 test
  case × 3 repetisi × 2/4/8 rank) identik bit-exact setelah dekode; `make
  test-mpi` juga lulus.
- Hasil kinerja: rasio median `Processing` terhitung 1.62×–13.70× pada tabel
  per-rank; bukan speedup compute-only atau end-to-end karena serial `Processing`
  memasukkan alokasi/zero-fill gambar sementara alokasi MPI terjadi sebelum
  timer. `v3_abyss` menyumbang maksimum dan sangat singkat. Bukti dan batas
  interpretasi ada di laporan Open MPI dan `src/open-mpi/output/run-20261012T1405+0700/`.

### Tugas Kecil 2 — OpenMP (selesai)

- Implementasi: `src/open_mp/mp.cpp`
- Laporan lengkap: [`src/open_mp/README.md`](src/open_mp/README.md)
- Strategi: pembagian baris dinamis antar-thread dalam satu proses dan satu
  buffer gambar bersama. `saveJPG` tetap dikerjakan setelah komputasi selesai.

### Tugas Kecil 3 — AVX2 (selesai)

- Implementasi: `src/avx2/avx2.cpp`; empat lane `double`, mask aktif, dan counter AVX2.
- Penjelasan implementasi dan cara menjalankan: [`src/avx2/README.md`](src/avx2/README.md).
- Dikompilasi dengan `-O2 -mavx2` sesuai revisi spesifikasi; serial
  tetap tanpa flag optimasi. Hasil AVX2 identik dengan serial setelah dekode.
- Speedup median `Processing`: **5.49×** pada Intel Core i7-13620H untuk
  pembandingan yang terdokumentasi antara serial tanpa optimasi dan AVX2 `-O2`.
  Hasil ini bukan perbandingan dengan serial `-O2`.
- Tabel waktu, metode pengukuran, dan pembandingan gambar ada di laporan AVX2.
  Dua gambar `v1_sprint` yang ditampilkan tersimpan di `src/avx2/output/images/`.

### Tugas Kecil 4 — CUDA

- Implementasi: `src/cuda/cuda.cu`; satu thread GPU per piksel, blok 32 × 8.
- Laporan dan petunjuk: [`src/cuda/README.md`](src/cuda/README.md).
- Rerun native matched-`-O3` (12 Oktober 2026): 21/21 pasangan JPG identik
  setelah dekode; median speedup `Processing` 13.00× (rentang 2.12×–20.64×).
  Tabel dan arsip bukti ada di
  [`src/cuda/output/run-20261012-195042/`](src/cuda/output/run-20261012-195042/).
- Verifikasi ini memperbarui dokumentasi pada main; tag `tucil-4` tidak dibuat
  atau dipindahkan. Status administratif pengumpulan dan demo tidak dinyatakan
  selesai.

## Struktur Repository

```text
src/serial/     Baseline serial
src/open-mpi/   Tugas Kecil 1 — Open MPI (kode, laporan, test, cluster Docker)
src/open_mp/    Tugas Kecil 2 — OpenMP
src/avx2/       Tugas Kecil 3 — AVX2
src/cuda/       Tugas Kecil 4 — CUDA
test_cases/     Parameter test case (TESTCASE.MD) dan gambar contoh
Makefile        Build serial, Open MPI, OpenMP, AVX2, pengujian, format
```

Setiap folder tugas kecil memiliki `README.md` berisi laporan masing-masing.

## Prasyarat

- C++ compiler dengan dukungan C++17
- GNU Make
- `pkg-config`
- OpenCV development package (modul `core` dan `imgcodecs`)
- Open MPI (`mpic++`, `mpirun`) untuk target `mpi`
- Compiler dengan dukungan OpenMP (`-fopenmp`) untuk target `openmp`
- CPU x86 dengan dukungan AVX2 untuk target `avx2`
- CUDA Toolkit (`nvcc`) dan GPU NVIDIA untuk target `cuda`
- Perbandingan lintas-milestone wajib dilakukan pada perangkat fisik yang sama;
  gunakan execution environment yang sama bila memungkinkan.
- `clang-format` untuk target `format` dan `format-check`
- Docker dengan Docker Compose (opsional, untuk cluster Open MPI multi-node)

Contoh pemasangan dependensi:

```bash
# Ubuntu / Debian
sudo apt install build-essential pkg-config libopencv-dev openmpi-bin libopenmpi-dev

# macOS (Homebrew)
brew install open-mpi pkg-config opencv
```

## Perintah

```bash
make help          # daftar perintah
make build         # build baseline serial
make build-o3      # build serial -O3 sebagai baseline CPU CUDA
make mpi           # build versi Open MPI
make openmp        # build versi OpenMP
make avx2          # build versi AVX2 (-O2 -mavx2)
make cuda          # build CUDA (memerlukan nvcc dan GPU NVIDIA untuk run)
make test-cuda     # tes correctness CUDA, memerlukan Python 3
make benchmark-cuda # 7 kasus resmi, 3 pengukuran serial/CUDA per kasus
make test-mpi      # bandingkan gambar serial dan Open MPI piksel demi piksel
make test-openmp   # render ulang dan bandingkan gambar serial dan OpenMP
make test-avx2     # render ulang dan bandingkan gambar serial dan AVX2
make format-check  # cek format C++ tanpa mengubah file
make format        # format file C++ di tempat
make clean         # hapus hasil build dan keluaran serial
```

Makefile mendeteksi paket OpenCV secara otomatis: `opencv4` bila tersedia,
jika tidak `opencv5`. Untuk memaksa paket tertentu:

```bash
make OPENCV_PKG=opencv4 build
```

Serial, Open MPI, dan OpenMP dikompilasi tanpa flag optimasi compiler (`-O1`,
`-O2`, dan sejenisnya), sesuai spesifikasi tugas. Implementasi AVX2 dikompilasi
dengan `-O2 -mavx2` sesuai revisi spesifikasi Tucil 3; alasannya
dijelaskan di [`src/avx2/README.md`](src/avx2/README.md).

CUDA dan baseline serial CPU untuk benchmark CUDA sama-sama memakai `-O3`.
Runner CUDA membangun ulang kedua profil sebelum menjalankan tes atau benchmark.

## Menjalankan

Semua program memakai format argumen yang sama:

```text
<program> <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

| Argumen | Arti | Batasan |
|---------|------|---------|
| `w`  | lebar gambar        | `w > 0` |
| `h`  | tinggi gambar       | `h > 0` |
| `k`  | iterasi maksimum    | `k > 0` |
| `cR` | titik fokus riil    | `-2 <= cR <= 2` |
| `cI` | titik fokus imajiner| `-2 <= cI <= 2` |
| `vW` | lebar viewport/zoom | `0 < vW <= 2.25` |

Versi serial:

```bash
make build
./src/serial/serial 1024 1024 1000 -0.75 0.1 0.1 output.jpg > output.txt
```

Versi Open MPI (empat proses pada satu host):

```bash
make mpi
mpirun --bind-to none --oversubscribe -n 4 ./src/open-mpi/mpi 1024 1024 1000 -0.75 0.1 0.1 output.jpg > output.txt
```

Versi OpenMP (empat thread pada satu host):

```bash
make openmp
OMP_NUM_THREADS=4 ./src/open_mp/mp 1024 1024 1000 -0.75 0.1 0.1 output.jpg > output.txt
```

Versi AVX2:

```bash
make avx2
./src/avx2/avx2 1024 1024 1000 -0.75 0.1 0.1 output.jpg > output.txt
```

Bila jumlah proses melebihi jumlah core yang tersedia, tambahkan
`--oversubscribe`. Untuk menjalankan lintas VM, buat `hostfile` berisi alamat
tiap VM lalu jalankan dari VM master:

```bash
mpirun --hostfile hostfile -n 4 ./src/open-mpi/mpi <w> <h> <k> <cR> <cI> <vW> output.jpg > output.txt
```

Program mencetak laporan ringkas ke stdout, memisahkan waktu `Processing`
(komputasi Mandelbrot) dan `Output` (penyimpanan JPG). Perbandingan kinerja
serial versus paralel memakai waktu `Processing`.

## Test Case

Parameter ketujuh test case ada di
[`test_cases/TESTCASE.MD`](test_cases/TESTCASE.MD). Contoh menjalankan test
case pertama (`v1_sprint`):

```bash
mpirun -n 4 ./src/open-mpi/mpi 1024 1024 1000 -0.75 0.1 0.1 v1_sprint.jpg > v1_sprint.txt
```

Hasil eksekusi test case untuk Tugas Kecil 1 tersimpan di
`src/open-mpi/output/Serial/` dan `src/open-mpi/output/Parallel/`, masing-masing
berisi berkas `.jpg` dan `.txt`.

Folder `test_cases/examples/` berisi gambar contoh bawaan template. Gambar
tersebut dibangkitkan sebelum koreksi rumus pemetaan piksel dalam spesifikasi,
sehingga bentuknya berbeda dengan keluaran program
saat ini. Acuan kebenaran yang dipakai adalah kesesuaian keluaran paralel
terhadap keluaran serial, sesuai komponen penilaian pada spesifikasi.

## Pengujian

```bash
make test-mpi
make test-openmp
```

`make test-mpi` membangun versi serial, versi Open MPI, dan pembanding
`compare_images`, lalu menjalankan `src/open-mpi/test_mpi.sh`. Skrip tersebut
merender beberapa kasus dengan tinggi gambar yang tidak habis dibagi jumlah
proses (1, 2, dan 4 proses), membandingkan hasilnya piksel demi piksel, serta
memastikan input tidak valid dan output yang tidak dapat ditulis gagal dengan
pesan error.

`make test-openmp` memakai pembanding yang sama untuk hasil serial dan OpenMP
dengan 1, 2, dan 4 thread pada kasus kecil dan `v1_sprint`, serta menguji
input tidak valid dan kegagalan penulisan JPG. Semua render tes disimpan
sementara dan tidak menimpa artefak benchmark.

Untuk membandingkan hasil AVX2, gunakan pembanding yang sudah tersedia:

```bash
make build avx2 src/open-mpi/compare_images
./src/serial/serial 1024 1024 1000 -0.75 0.1 0.1 serial.jpg > serial.txt
./src/avx2/avx2 1024 1024 1000 -0.75 0.1 0.1 avx2.jpg > avx2.txt
./src/open-mpi/compare_images serial.jpg avx2.jpg
```

Pembanding tidak memerlukan MPI. Exit code nol tanpa pesan berarti ukuran,
tipe, dan nilai piksel JPG hasil dekode identik. Ulangi dengan parameter
ketujuh kasus di `test_cases/TESTCASE.MD`; untuk pengukuran performa, jalankan
serial dan AVX2 berurutan pada mesin yang sama dan bandingkan `Processing`.
Metode dan hasil tiga pengukuran per kasus dijelaskan di laporan AVX2.

## Cluster Open MPI dengan Docker Compose

`src/open-mpi/docker/` berisi konfigurasi untuk menjalankan Open MPI pada
beberapa container terpisah sebagai simulasi multi-node:

Untuk empat container pada satu perangkat fisik dengan tepat satu rank per
container, tetapkan satu slot per container. `cluster.sh up` menulis hostfile
`node1 slots=1` hingga `node4 slots=1`; `run 4` meminta empat rank, dan
`--map-by ppr:1:node` menegaskan satu rank per node saat didukung Open MPI:

```bash
cd src/open-mpi/docker
bash cluster.sh up 4 1
bash cluster.sh compile
bash cluster.sh run 4 17 5 64 -0.75 0.1 0.1 src/open-mpi/output/deployment/four-containers.jpg > src/open-mpi/output/deployment/four-containers.txt
bash cluster.sh down
```

Perintah `run` helper saat ini tidak menerima opsi mapping tambahan; ia
menempatkan empat rank ke empat node karena hostfile menyediakan tepat satu
slot per node. Contoh `mpirun --map-by ppr:1:node --hostfile
src/open-mpi/docker/hostfile -n 4 ...` adalah padanan langsung bila ingin
menetapkan mapping secara eksplisit dari dalam cluster. Verifikasi native 63
gambar pada laporan Open MPI bukan pengujian container. Jalankan `down` hanya
untuk cluster yang dimulai sendiri.

Detail lengkapnya ada di [`src/open-mpi/README.md`](src/open-mpi/README.md).
