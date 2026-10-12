# Tugas Kecil 4 — Mandelbrot dengan CUDA

Kelompok **PanitiaLapanganZonaK1**, kelas **K01**.

| Nama | NIM |
|---|---|
| Arghawisesa Dwinanda A | 13524100 |
| Samuelson Dharmawan T | 13524001 |
| Neswa Eka Anggara | 13524136 |
| Nicholas Wise Saragih S | 13524037 |

## 1. Introduction

Program membuat gambar Mandelbrot dari parameter numerik. Setiap piksel
menghitung iterasi `z = z*z + c`, kemudian mengubah jumlah iterasi menjadi
warna. Tidak ada gambar input. Versi CUDA membagikan perhitungan piksel ke
thread GPU NVIDIA. Baseline pembanding tetap `src/serial/serial.cpp`.

## 2. Theory: Parallelizable Operations

Setiap piksel hanya membutuhkan koordinatnya dan parameter viewport. Karena
piksel tidak bergantung satu sama lain, pemeriksaan cardioid/bulb, iterasi,
smoothing, dan pewarnaan semuanya dapat dijalankan pada GPU. Penulisan JPG
menggunakan OpenCV di CPU setelah hasil GPU disalin kembali.

Urutan iterasi dalam satu piksel tetap berurutan: iterasi berikutnya membutuhkan
hasil sebelumnya. Jumlah iterasi bisa berbeda antar-piksel.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

Satu thread GPU menghitung satu piksel. Satu blok berisi **32 x 8 = 256 thread**.
Grid menutupi seluruh gambar; jumlah blok bertambah mengikuti ukuran gambar.
Kolom piksel bersebelahan dikerjakan oleh thread bersebelahan. Banyak blok
memberi GPU pekerjaan untuk dibagikan ke multiprocessor yang tersedia.
Ini tidak berarti seluruh CUDA core selalu aktif: utilisasi juga tergantung
resolusi, register, kemampuan GPU, dan variasi iterasi tiap piksel.

Alur program:

1. CPU memvalidasi argumen, lalu `cudaFree(0)` menginisialisasi context CUDA
   sebelum timer dimulai.
2. CPU menyiapkan buffer gambar, kemudian `cudaMalloc` mengalokasikan buffer BGR di GPU.
3. Kernel menghitung koordinat dan warna setiap piksel.
4. `cudaGetLastError` memeriksa peluncuran kernel; `cudaDeviceSynchronize`
   menunggu kernel selesai sekaligus memeriksa error saat eksekusi.
5. `cudaMemcpy` menyalin gambar dari GPU ke CPU, kemudian `cudaFree`
   membebaskan buffer GPU. Setiap pemanggilan CUDA dibungkus `CUDA_CHECK`;
   jika gagal, program mencetak pesan error dan berhenti dengan exit code 1.
6. CPU menyimpan gambar lewat `cv::imwrite`.

Tidak diperlukan input buffer GPU, atomic, lock, shared memory, atau sinkronisasi
antar-thread: setiap thread menulis tiga byte milik pikselnya sendiri. Palet
kecil yang sama dipakai semua thread melalui CUDA constant memory.

### 3.2 Code Modifications

Serial memilih piksel melalui dua loop:

```cpp
for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
        // hitung dan tulis piksel (x, y)
    }
}
```

CUDA mengambil koordinat dari posisi thread:

```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
if (x >= w || y >= h) {
    return;
}
// hitung dan tulis piksel (x, y)
```

Penjagaan batas diperlukan ketika ukuran gambar bukan kelipatan 32 x 8.
Kernel dipanggil menggunakan:

```cpp
dim3 threads(32, 8);
dim3 blocks((w - 1) / threads.x + 1, (h - 1) / threads.y + 1);
mandelbrotKernel<<<blocks, threads>>>(d_pixels, w, h, k, cR, cI, vW, vH);
```

`<<<blocks, threads>>>` adalah sintaks CUDA untuk menjalankan fungsi di GPU.
`__global__` menandai kernel; `__device__` menandai fungsi/data GPU;
`__constant__` menyimpan palet dalam memori konstan GPU.

Rumus koordinat, palet Ember, pemeriksaan interior, dan smoothing mengikuti
baseline. Presisi tetap `double`, terutama untuk viewport deep zoom.
Flag build: `nvcc -std=c++17 -O3 -arch=native --fmad=false`; the CPU serial
baseline uses `g++ -O3`. Both retain `double` precision.

- `-O3` is used for both CPU and CUDA builds, so the comparison does not
  intentionally give one implementation a higher optimization level.
- `-arch=native`: nvcc membuat kode mesin untuk GPU yang terpasang, sehingga
  driver tidak perlu mengompilasi PTX (JIT) saat program dijalankan.
- `--fmad=false`: perkalian dan penjumlahan tidak digabung menjadi FMA, karena
  serial x86 juga tidak memakai FMA. Ini pengaturan pembulatan, bukan percepatan.
- Tidak memakai `--use_fast_math`, karena fungsi matematika presisi rendah akan
  mengubah warna.

## 4. Results and Evaluation

Benchmark archive dibuat pada **11 Oktober 2026**. Detail perintah, versi perangkat,
hash sumber, stdout/stderr setiap proses, JPG, dan hasil comparator disimpan di
[`output/run-20261011-101548/`](output/run-20261011-101548/). Build, regression,
Ringkasan correctness, data mentah, hasil build, dan regresi ada di folder tersebut.

Lingkungan: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB; driver 615.71.09;
CUDA UMD 13.4), NVCC 13.4.92, GCC 16.2.1, OpenCV 5.0.0, Intel Core i7-13620H (16
logical CPU), Linux x86_64. RAM terpasang 31 GiB. This is a historical archive:
the recorded serial build had no optimization flag, and earlier MPI/OpenMP
milestones used different physical hosts. Do not treat these timings as a
corrected cross-milestone comparison. Saved metadata, logs, and measurements
remain intact; rerun on one physical device for the demo/report and all tests
before claiming comparable results. Using the same execution environment is
preferred.

### 4.1 Correctness

`make test-cuda` membandingkan piksel hasil dekode OpenCV dengan serial secara
exact. Tes memakai PNG agar kompresi JPG tidak menutupi perbedaan kecil. Delapan
pasangan PNG lulus, termasuk:

- 1 x 1 dengan batas satu iterasi.
- 17 x 5 dan 65 x 19: ukuran bukan kelipatan ukuran blok.
- Viewport interior, titik yang escape, dan batas dua iterasi.
- Deep zoom 65 x 33 dan `v1_sprint` penuh.
- Angka salah format/sufiks, argumen tambahan, NaN/infinity, parameter di luar
  batas, ukuran buffer melebihi `vector::max_size()`, dan output gagal.

CUDA dan CPU dapat memiliki pembulatan fungsi `log`, `log2`, atau `pow` yang
sedikit berbeda. Menonaktifkan FMA mengurangi satu sumber perbedaan, tetapi
**tidak menjamin kesamaan bit**. Tes tidak memakai toleransi tersembunyi:
perbedaan tetap dilaporkan sebagai FAIL untuk dianalisis.

### 4.2 Archived Performance Measurements (rerun required)

The archived run read seven official parameters from `test_cases/TESTCASE.MD`
and ran serial and CUDA on the same host,
masing-masing tiga kali per kasus, dan menyimpan semua JPG serta log stdout dan
stderr per proses. Urutan serial/CUDA bergantian antar-pengukuran. Catatan
comparator disimpan untuk setiap pasangan.

Folder `output/run-20261011-101548/` berisi:

- `Serial/` dan `CUDA/`: gambar dan log setiap pengukuran.
- `measurements.csv`: 21 sampel mentah arsip; berisi Processing, Output, Kernel,
  Memcpy, dan hasil comparator. Arsip ini tidak mencatat Alloc/Free terpisah.
- `summary.csv`: median komponen yang tersedia dalam arsip, total, dan speedup
  Processing tiap kasus.
- `summary.md`, `correctness.txt`, build log, dan regression logs.
- `environment.txt`: CPU, RAM, GPU, OS, compiler, dan hash source.

Important: the archive's serial binary was built without `-O3`, while the
corrected benchmark builds serial and CUDA with `-O3`. These figures are not
results for the corrected profiles. Keep them as historical evidence; do not
relabel or overwrite them. A fresh benchmark is required.

Skrip menghasilkan data mentah, gambar, log, dan `summary.md`. `summary.csv`,
`correctness.txt`, serta catatan build/regresi dirangkum saat verifikasi final.

Skrip tetap menyimpan tabel jika gambar berbeda, tetapi mengembalikan exit code
bukan nol. Kegagalan eksekusi menghentikan benchmark; hasil pengukuran yang sudah
selesai tetap ada di CSV. Direktori output yang sudah ada tidak ditimpa.

Tabel median per kasus (ms), dari tiga pengukuran mentah; total adalah jumlah
median Processing dan median Output, bukan median total per run:

| Kasus | Serial Processing | Serial Output | Serial total | CUDA Processing | CUDA Output | CUDA total | Kernel | Memcpy | Speedup Processing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1_sprint (1024²) | 353 | 2 | 355 | 23 | 2 | 25 | 21 | 0 | 15.35x |
| v2_resolution (8192²) | 8344 | 111 | 8455 | 360 | 116 | 476 | 273 | 16 | 23.18x |
| v3_abyss (2160²) | 131 | 7 | 138 | 8 | 7 | 15 | 2 | 1 | 16.38x |
| v4_chaos (2160²) | 28815 | 8 | 28823 | 605 | 9 | 614 | 598 | 1 | 47.63x |
| v5_needle (4096²) | 3467 | 27 | 3494 | 126 | 28 | 154 | 105 | 4 | 27.52x |
| v6_denormal (2160²) | 26693 | 9 | 26702 | 573 | 8 | 581 | 566 | 1 | 46.58x |
| v7_universal (8192²) | 27937 | 109 | 28046 | 760 | 111 | 871 | 675 | 16 | 36.76x |

The table above is preserved from the unoptimized-serial archive. It predates
separate `cudaMalloc`/`cudaFree` timing columns, so those historical component
values cannot be reconstructed from the saved logs; only the current runner
will record them separately.

Hasil comparator pada semua kasus: ukuran sama, selisih kanal maksimum 0, dan 0 piksel
berbeda dari seluruh piksel yang dibandingkan.

Waktu internal dibulatkan ke milidetik. `Kernel` adalah waktu tahap kernel
paralel (peluncuran dan sinkronisasi kernel); ini bukan speedup end-to-end.
`Alloc`, `Memcpy`, dan `Free` mencatat overhead alokasi device, transfer
device-to-host, dan pembebasan device secara terpisah. `Processing` mencakup
buffer CPU, alokasi device, tahap kernel, transfer, dan free, sehingga speedup
yang dilaporkan adalah perbandingan end-to-end serial `Processing` terhadap
CUDA `Processing`, bukan percepatan kernel saja. Komponen dapat terpengaruh
pembulatan milidetik. `Output` hanya mengukur `cv::imwrite` di CPU. Dari ketujuh kasus,
speedup minimum 15.35x, maksimum 47.63x, median 27.52x, dan rata-rata aritmetika
30.48x; nilai presisi lengkap ada di `summary.csv`.

`v4_chaos` memiliki speedup terbesar (47.63x), `v1_sprint` terkecil (15.35x).
`v3_abyss` hanya membutuhkan median CUDA Processing 8 ms, sehingga hasil pendek
peka terhadap resolusi waktu. Kasus 8192² menunjukkan CUDA Output 116/111 ms.
Kernel membentuk sebagian besar Processing pada deep zoom `v4_chaos` dan
`v6_denormal`. Ini pengamatan pada satu RTX 4060 Laptop GPU, bukan jaminan untuk
perangkat atau parameter lain.

Ketujuh gambar Serial dibuka untuk inspeksi. Sprint berupa bidang jingga yang
menyempit ke bawah, diapit wilayah hitam dan tepian spiral rinci; resolution hampir rata jingga;
abyss hitam seluruhnya; chaos berupa bidang kuning pucat dengan motif halus di
dekat tengah; needle hampir rata jingga; denormal kuning pucat bermotif tipis;
universal berlatar jingga dengan cabang fraktal terutama di kiri atas. Semua 21
pasangan mempunyai ukuran dan tipe sama serta nol channel berbeda setelah
dekode JPG (`cv::NORM_INF = 0`).

| Kasus | Ukuran | Hasil dekode | Tampilan aktual |
|---|---:|---|---|
| v1_sprint | 1024×1024 | 0 channel berbeda | Bidang jingga menyempit ke bawah, tepian spiral rinci di antara wilayah hitam |
| v2_resolution | 8192×8192 | 0 channel berbeda | Hampir seluruh bidang jingga seragam |
| v3_abyss | 2160×2160 | 0 channel berbeda | Hitam merata |
| v4_chaos | 2160×2160 | 0 channel berbeda | Kuning pucat, detail fraktal halus dekat tengah |
| v5_needle | 4096×4096 | 0 channel berbeda | Hampir seragam jingga |
| v6_denormal | 2160×2160 | 0 channel berbeda | Bidang kuning pucat dengan tekstur halus |
| v7_universal | 8192×8192 | 0 channel berbeda | Cabang fraktal rinci di kiri atas, bidang jingga di sekitarnya |

| Kasus resmi `v1_sprint` | Kasus resmi `v4_chaos` |
|---|---|
| Serial<br><img src="output/run-20261011-101548/Serial/v1_sprint_1.jpg" width="220"><br>CUDA<br><img src="output/run-20261011-101548/CUDA/v1_sprint_1.jpg" width="220"> | Serial<br><img src="output/run-20261011-101548/Serial/v4_chaos_1.jpg" width="220"><br>CUDA<br><img src="output/run-20261011-101548/CUDA/v4_chaos_1.jpg" width="220"> |

Tautan Serial untuk lima kasus lainnya: [v2_resolution](output/run-20261011-101548/Serial/v2_resolution_1.jpg), [v3_abyss](output/run-20261011-101548/Serial/v3_abyss_1.jpg), [v5_needle](output/run-20261011-101548/Serial/v5_needle_1.jpg), [v6_denormal](output/run-20261011-101548/Serial/v6_denormal_1.jpg), [v7_universal](output/run-20261011-101548/Serial/v7_universal_1.jpg). Folder `CUDA/` memuat pasangan CUDA dan 21 catatan comparator.

### 4.3 Demo images and samples

Gunakan dua kasus yang sama di atas untuk demo: `v1_sprint` (median Processing
353 ms Serial / 23 ms CUDA, 15.35x) dan `v4_chaos` (28815 / 605 ms, 47.63x).
Koordinat `(x,y)` dimulai dari kiri atas; center adalah `(floor(w/2),floor(h/2))`.
Sampel dari JPEG terdekode ditampilkan dalam urutan BGR seperti buffer program:

| Case | Position | Serial BGR | CUDA BGR |
|---|---|---|---|
| v1_sprint | `(0,0)` top-left | `(0,1,0)` | `(0,1,0)` |
| v1_sprint | `(512,512)` center | `(57,187,252)` | `(57,187,252)` |
| v1_sprint | `(1023,1023)` bottom-right | `(0,0,0)` | `(0,0,0)` |
| v4_chaos | `(0,0)` top-left | `(124,223,255)` | `(124,223,255)` |
| v4_chaos | `(1080,1080)` center | `(149,231,255)` | `(149,231,255)` |
| v4_chaos | `(2159,2159)` bottom-right | `(124,223,255)` | `(124,223,255)` |

### 4.4 Speedup and Timing

`End-to-end speedup = median serial Processing / median CUDA Processing`.
The `Kernel` timing is reported separately to characterize only the parallel
kernel stage; it is not divided into the serial Processing time as a speedup.

`Processing` CUDA is end-to-end: it includes CPU/GPU buffer allocation, the
kernel stage, synchronization, device-to-host transfer, and GPU free, versus
the serial `mandelbrot()` time. `Kernel` is timed separately around launch and
synchronization to characterize the parallel compute stage; it is not the
end-to-end speedup metric. `Alloc`, `Memcpy`, and `Free` expose GPU allocation,
transfer, and release overhead. CUDA initialization is outside the timer via
`cudaFree(0)`. This one-time cost is not algorithm work and can exceed the
kernel time in small cases:

```
Timing (ms)
  Processing : <buffer CPU + alokasi + kernel + transfer + free>
    Alloc    : <cudaMalloc>
    Kernel   : <parallel kernel stage>
    Memcpy   : <transfer GPU -> CPU>
    Free     : <cudaFree>
  Output     : <cv::imwrite>
```

`Output` hanya mencakup penulisan gambar.

Tidak membagi speedup dengan jumlah CUDA core untuk menghitung efisiensi:
CUDA core bukan padanan langsung proses MPI atau thread CPU. Bandingkan
Processing, kemudian jelaskan overhead dan karakter GPU yang benar-benar diuji.

## 5. Discussion

Pemetaan satu thread per piksel sederhana dan tidak memerlukan komunikasi
antar-thread. Blok 32 x 8 memberi 256 thread dan baris piksel berdekatan dalam
satu warp. Pada batas fraktal, thread satu warp bisa menjalankan jumlah iterasi
berbeda; sebagian thread akan menunggu thread lain yang lebih lama.

Transfer gambar dan inisialisasi CUDA dapat mendominasi kasus pendek, termasuk
viewport yang seluruhnya berada dalam cardioid. Presisi double dipertahankan
untuk correctness; throughput double bervariasi antar-GPU. Karena itu speedup
per kasus harus diukur, bukan diasumsikan dari jumlah core.

Hasil menunjukkan biaya total bergantung pada beban iterasi dan resolusi;
arsip historis tidak memisahkan alokasi/free dari `Processing`, tetapi runner
saat ini mencatat `Alloc` dan `Free` secara terpisah. Keduanya tetap termasuk
dalam waktu `Processing`.
Tiga pengulangan dilakukan tanpa mengunci affinity CPU atau frekuensi CPU/GPU.
Kesamaan PNG/JPG setelah dekode tidak membuktikan semua intermediate
floating-point identik; pengujian tidak mengukur utilisasi setiap CUDA core.

## 6. Conclusion

Pada arsip historis ini, hasil decode JPG CUDA identik dengan Serial untuk
semua 21 pengulangan. Angka speedup 15.35x–47.63x berasal dari serial yang
belum dikompilasi `-O3`, sehingga bukan hasil perbandingan dengan profil
terkoreksi. Rerun dengan benchmark saat ini diperlukan untuk klaim performa
baru; arsip dan hasil correctness lama tetap dipertahankan.

## 7. Additional Notes

- Input: `w, h, k > 0`, `-2 <= cR, cI <= 2`, dan `0 < vW <= 2.25`.
- Rumus imajiner yang dipakai:
  `cI + vH/2 - ((y + 0.5)/h)*vH`.
- Gambar dibandingkan dengan baseline yang dijalankan ulang pada perangkat
  fisik yang sama; gunakan execution environment yang sama bila memungkinkan,
  bukan mengandalkan gambar contoh lama atau timing tugas lain.
- Seluruh tes resmi memakai JPG; PNG hanya dipakai tes correctness tambahan.
- Skrip tes tidak melakukan commit/push otomatis.

## 8. References

1. `src/serial/serial.cpp`, baseline numerik dan palet.
2. [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html).
3. [NVCC — pengaturan fmad](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html).

## 9. How to Run

### Linux dengan NVIDIA GPU dan CUDA Toolkit

Selain `nvcc`, perlu `g++`, Make, Python 3, `pkg-config`, dan OpenCV development.
Dari root repo:

```bash
make -B CXX=g++ build-o3 cuda src/open-mpi/compare_images
python3 test_build_profiles.py
make test-cuda
make benchmark-cuda
```

Build langsung:

```bash
g++ -std=c++17 -O3 src/serial/serial.cpp -o src/serial/serial-o3 \
  $(pkg-config --cflags --libs opencv5)
nvcc -std=c++17 -O3 -arch=native --fmad=false src/cuda/cuda.cu -o src/cuda/cuda \
  $(pkg-config --cflags --libs opencv5)
```

Contoh eksekusi:

```bash
./src/cuda/cuda 1024 1024 1000 -0.75 0.1 0.1 cuda.jpg > cuda.txt
```

Untuk mengatur jumlah pengukuran:

```bash
python3 src/cuda/test_cuda.py --benchmark --repeats 5 --output src/cuda/output/rerun-YYYYMMDD
```

Makefile mendeteksi `opencv4` atau `opencv5`. Binary CUDA memerlukan GPU NVIDIA
beserta driver yang kompatibel. Hasil benchmark disimpan ke direktori baru
`src/cuda/output/run-<waktu>/`; direktori final pada verifikasi ini adalah
`run-20261011-101548`. Tugas Kecil 4 memiliki deadline 12 Oktober 2026 pukul
23:30 WIB dan tag pengumpulan `tucil-4`; verifikasi ini tidak membuat atau
memindahkan tag.

Untuk demo lokal, tampilkan status/log Git, spesifikasi GPU, build, dua pasangan
gambar, sampel piksel, dan waktu Processing. Jalankan dari root repo:

```bash
git status
git log --oneline
nvidia-smi
make build-o3 cuda src/open-mpi/compare_images
./src/serial/serial-o3 1024 1024 1000 -0.75 0.1 0.1 /tmp/sprint-serial.jpg > /tmp/sprint-serial.txt
./src/cuda/cuda 1024 1024 1000 -0.75 0.1 0.1 /tmp/sprint-cuda.jpg > /tmp/sprint-cuda.txt
./src/open-mpi/compare_images /tmp/sprint-serial.jpg /tmp/sprint-cuda.jpg
./src/serial/serial-o3 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 /tmp/chaos-serial.jpg > /tmp/chaos-serial.txt
./src/cuda/cuda 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 /tmp/chaos-cuda.jpg > /tmp/chaos-cuda.txt
./src/open-mpi/compare_images /tmp/chaos-serial.jpg /tmp/chaos-cuda.jpg
```

Jika waktu menunggu dipotong dari video, timestamp mulai/selesai tetap terlihat.
Demo seluruh tugas maksimal 20 menit, dikumpulkan 18 Oktober 2026 pukul 19:30 WIB.
