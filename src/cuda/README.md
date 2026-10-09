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
dim3 blocks((w + threads.x - 1) / threads.x,
            (h + threads.y - 1) / threads.y);
mandelbrotKernel<<<blocks, threads>>>(d_pixels, w, h, k, cR, cI, vW, vH);
```

`<<<blocks, threads>>>` adalah sintaks CUDA untuk menjalankan fungsi di GPU.
`__global__` menandai kernel; `__device__` menandai fungsi/data GPU;
`__constant__` menyimpan palet dalam memori konstan GPU.

Rumus koordinat, palet Ember, pemeriksaan interior, dan smoothing mengikuti
baseline. Presisi tetap `double`, terutama untuk viewport deep zoom.
Flag build: `nvcc -std=c++17 -O3 -arch=native --fmad=false`.

- `-O3`: sesuai jawaban QnA #28 ("disamakan -O3"). Device code nvcc memang
  sudah dioptimasi -O3 secara default; flag ini menyamakan bagian host.
- `-arch=native`: nvcc membuat kode mesin untuk GPU yang terpasang, sehingga
  driver tidak perlu mengompilasi PTX (JIT) saat program dijalankan.
- `--fmad=false`: perkalian dan penjumlahan tidak digabung menjadi FMA, karena
  serial x86 juga tidak memakai FMA. Ini pengaturan pembulatan, bukan percepatan.
- Tidak memakai `--use_fast_math`, karena fungsi matematika presisi rendah akan
  mengubah warna.

## 4. Results and Evaluation

**Status: pengukuran di device pengujian belum dilakukan.** Semua angka
diambil dari device yang juga menjalankan tucil 1–3 (QnA #24: semua tucil
dijalankan di perangkat fisik yang sama), dan spesifikasi GPU-nya dicatat
lewat `nvidia-smi`.

### 4.1 Correctness

`make test-cuda` membandingkan piksel hasil dekode OpenCV dengan serial secara
exact. Tes memakai PNG agar kompresi JPG tidak menutupi perbedaan kecil. Kasus:

- 1 x 1 dengan batas satu iterasi.
- 17 x 5 dan 65 x 19: ukuran bukan kelipatan ukuran blok.
- Viewport interior, titik yang escape, dan batas dua iterasi.
- Deep zoom 65 x 33 dan `v1_sprint` penuh.
- Angka salah format, NaN/infinity, parameter di luar batas, dan output gagal.

CUDA dan CPU dapat memiliki pembulatan fungsi `log`, `log2`, atau `pow` yang
sedikit berbeda. Menonaktifkan FMA mengurangi satu sumber perbedaan, tetapi
**tidak menjamin kesamaan bit**. Tes tidak memakai toleransi tersembunyi:
perbedaan tetap dilaporkan sebagai FAIL untuk dianalisis.

### 4.2 Performance Comparison

`make benchmark-cuda` membaca tujuh parameter resmi dari
`test_cases/TESTCASE.MD`, menjalankan serial dan CUDA pada host yang sama,
masing-masing tiga kali per kasus, dan menyimpan semua JPG serta log stdout dan
stderr. Urutan serial/CUDA bergantian antar-pengukuran.

Folder baru `output/run-<waktu>/` berisi:

- `Serial/` dan `CUDA/`: gambar dan log setiap pengukuran.
- `measurements.csv`: Processing dan Output tiap program, Kernel dan Memcpy
  CUDA, serta hasil komparasi.
- `summary.md`: median Processing, speedup, dan status kesamaan gambar.
- `environment.txt`: CPU, RAM, GPU, OS, compiler, dan hash source.

Skrip tetap menyimpan tabel jika gambar berbeda, tetapi mengembalikan exit code
bukan nol. Kegagalan eksekusi menghentikan benchmark; hasil pengukuran yang sudah
selesai tetap ada di CSV. Direktori output yang sudah ada tidak ditimpa.

Setelah benchmark dijalankan, masukkan spesifikasi lingkungan, tabel dari
`summary.md`, tabel waktu Output dari CSV, serta gambar pembanding ke laporan
ini.

### 4.3 Speedup and Timing

`Speedup = median Processing serial / median Processing CUDA`.

`Processing` CUDA mencakup alokasi buffer CPU/GPU, kernel, sinkronisasi,
transfer GPU ke CPU, dan pembebasan memori GPU, sama dengan bagian `mandelbrot()`
pada serial. Inisialisasi context CUDA dijalankan sebelum timer lewat
`cudaFree(0)`. Biaya ini satu kali per proses, bukan bagian algoritma, dan pada
kasus kecil bisa lebih besar daripada kernelnya sendiri. Sesuai QnA #26, waktu
kernel dan transfer juga dicetak terpisah:

```
Timing (ms)
  Processing : <alokasi + kernel + memcpy + free>
    Kernel   : <kernel saja>
    Memcpy   : <transfer GPU -> CPU>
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

Analisis kasus tercepat/terlambat ditulis setelah hasil benchmark tersedia.

## 6. Conclusion

Implementasi memindahkan komputasi dan pewarnaan piksel ke GPU, dengan buffer
hasil disalin ke CPU untuk I/O OpenCV. Kesimpulan correctness GPU dan
efektivitas percepatan ditulis setelah benchmark di device pengujian.

## 7. Additional Notes

- Input: `w, h, k > 0`, `-2 <= cR, cI <= 2`, dan `0 < vW <= 2.25`.
- Rumus imajiner mengikuti koreksi QnA:
  `cI + vH/2 - ((y + 0.5)/h)*vH`.
- Gambar dibandingkan dengan baseline yang dijalankan ulang pada lingkungan
  yang sama, bukan mengandalkan gambar contoh lama atau timing tugas lain.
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
make -B CXX=g++ build cuda src/open-mpi/compare_images
make test-cuda
make benchmark-cuda
```

Build langsung:

```bash
nvcc -std=c++17 -O3 -arch=native --fmad=false src/cuda/cuda.cu -o src/cuda/cuda \
  $(pkg-config --cflags --libs opencv4)
```

Contoh eksekusi:

```bash
./src/cuda/cuda 1024 1024 1000 -0.75 0.1 0.1 cuda.jpg > cuda.txt
```

Untuk mengatur jumlah pengukuran:

```bash
python3 src/cuda/test_cuda.py --benchmark --repeats 5
```

Makefile mendeteksi `opencv4` atau `opencv5`. Binary CUDA memerlukan GPU NVIDIA
beserta driver yang kompatibel. Hasil benchmark disimpan di
`src/cuda/output/run-<waktu>/` dan ikut di-push (QnA #3).
