# Parallelization Report — Mandelbrot Set Plotting with Open MPI

## Team Information
- **Team ID:** PanitiaLapanganZonaK1
- **Class:** K01

### Members
| Name                    | Student ID |
|-------------------------|------------|
| Arghawisesa Dwinanda A  | 13524100   |
| Samuelson Dharmawan T   | 13524001   |
| Neswa Eka Anggara       | 13524136   |
| Nicholas Wise Saragih S | 13524037   |



## List of Contents
- [Parallelization Report — Mandelbrot Set Plotting with Open MPI](#parallelization-report--mandelbrot-set-plotting-with-open-mpi)
  - [Team Information](#team-information)
    - [Members](#members)
  - [List of Contents](#list-of-contents)
  - [1. Introduction](#1-introduction)
  - [2. Theory: Parallelizable Operations](#2-theory-parallelizable-operations)
  - [3. Code Changes and Implementation](#3-code-changes-and-implementation)
    - [3.1 Parallelization Strategy](#31-parallelization-strategy)
    - [3.2 Code Modifications](#32-code-modifications)
  - [4. Results and Evaluation](#4-results-and-evaluation)
    - [4.1 Correctness](#41-correctness)
    - [4.2 Performance Comparison](#42-performance-comparison)
      - [Serial Version](#serial-version)
      - [Parallel Version (Open MPI)](#parallel-version-open-mpi)
    - [4.3 Speedup and Efficiency](#43-speedup-and-efficiency)
  - [5. Discussion](#5-discussion)
  - [6. Conclusion](#6-conclusion)
  - [7. Additional Notes (Optional)](#7-additional-notes-optional)
  - [8. References](#8-references)
  - [9. How to Run](#9-how-to-run)
    - [Cluster Open MPI dengan Docker Compose](#cluster-open-mpi-dengan-docker-compose)



## 1. Introduction
Tugas ini memparalelkan program pemetaan himpunan Mandelbrot (*Mandelbrot Set Plotting*) menggunakan Open MPI. Program serial memetakan setiap piksel `(x, y)` ke bilangan kompleks `c = a + bi`, menjalankan iterasi escape-time `z(n+1) = z(n)^2 + c` dari `z(0) = 0` sampai `|z| > 2` atau jumlah iterasi mencapai batas maksimum `k`, lalu mengubah jumlah iterasi menjadi warna dan menyimpannya sebagai JPG.

Tujuan penerapan Open MPI adalah membagi komputasi piksel ke beberapa proses yang masing-masing memiliki memori sendiri (*distributed memory*) dan berkomunikasi lewat *message passing*, sehingga waktu `Processing` lebih kecil daripada versi serial.

Program ini tidak membaca gambar masukan. Gambar dibangkitkan sepenuhnya dari nilai piksel hasil iterasi escape-time, lalu ditulis ke JPG. Karena itu, beban yang diparalelkan adalah perhitungan nilai tiap piksel, bukan pemrosesan terhadap gambar yang sudah ada.



## 2. Theory: Parallelizable Operations
- Nilai setiap piksel hanya bergantung pada koordinatnya sendiri dan parameter `w, h, k, cR, cI, vW`. Tidak ada ketergantungan antar-piksel, sehingga baris gambar dapat dibagi ke beberapa proses MPI.
- Pengujian cardioid dan period-2 bulb dilakukan per piksel sebelum iterasi utama, sehingga ikut terparalelkan bersama iterasi escape-time.
- `saveJPG` (encoding JPG) tidak diparalelkan. Hanya rank 0 yang menyusun gambar penuh dan menulis file.
- Pembacaan dan validasi argumen dilakukan oleh rank 0, lalu nilainya disebarkan ke proses lain.
- Biaya per piksel bervariasi: piksel yang tidak pernah escape menjalankan hingga `k` iterasi, sedangkan piksel di dalam cardioid atau bulb dilewati. Akibatnya pembagian baris yang kontigu dapat menghasilkan beban komputasi yang tidak sama antar-proses.



## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Tinggi gambar `h` dibagi menjadi rentang baris kontigu, satu rentang untuk setiap rank. Untuk rank `rank` dari `size` proses:

```text
start = h * rank / size
end   = h * (rank + 1) / size
```

Rumus ini membagi sisa baris tanpa mengasumsikan `h` habis dibagi `size`, termasuk ketika jumlah proses lebih besar daripada jumlah baris.

Alur program:
1. Rank 0 membaca dan memvalidasi argumen, lalu menyebarkan status validasi dan parameter (`w, h, k, cR, cI, vW`) dengan `MPI_Bcast`.
2. Setiap rank menghitung baris `[start, end)` dan menyimpan hasilnya dalam buffer lokal BGR berukuran `(end - start) * w * 3`.
3. Waktu komputasi lokal diukur setelah `MPI_Barrier`. Waktu `Processing` yang dilaporkan adalah nilai maksimum antar-rank melalui `MPI_Reduce(..., MPI_MAX, ...)`.
4. Seluruh buffer lokal dikumpulkan ke rank 0 dengan `MPI_Gatherv`, memakai `recvcounts` dan `displs` agar partisi yang tidak merata tetap benar.
5. Rank 0 membuat `cv::Mat` dari buffer gabungan dan menulis JPG. Waktu `Output` adalah durasi penulisan JPG oleh rank 0.
6. Status penulisan disebarkan dengan `MPI_Bcast`, lalu rank 0 mencetak laporan ringkasan ke stdout.

Waktu `MPI_Gatherv` tidak termasuk dalam `Processing` maupun `Output`.

`make test-mpi` menguji 1, 2, dan 4 proses pada dua kasus sintetis. Pengukuran resmi yang dilaporkan di bawah menggunakan 2, 4, dan 8 rank.

Implementasi hanya memakai proses Open MPI (message passing) dan tidak memakai multithreading.

### 3.2 Code Modifications

**Before (serial version):**
```cpp
for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
        // ... hitung piksel (x, y) ...
        out.at(x, y, 2) = r;
        out.at(x, y, 1) = g;
        out.at(x, y, 0) = b;
    }
}
saveJPG(res, outputFile);
```

**After (parallel version with Open MPI — row distribution):**
```cpp
int start = h * rank / size;
int end = h * (rank + 1) / size;
int localBytes = (end - start) * w * 3;
std::vector<unsigned char> local(localBytes);

MPI_Barrier(MPI_COMM_WORLD);
double computeStart = MPI_Wtime();

for (int y = start; y < end; ++y) {
    for (int x = 0; x < w; ++x) {
        // ... hitung piksel (x, y) ...
        unsigned char *pixel = &local[((y - start) * w + x) * 3];
        pixel[2] = r;
        pixel[1] = g;
        pixel[0] = b;
    }
}

double localCompute = MPI_Wtime() - computeStart;
double processing = 0.0;
MPI_Reduce(&localCompute, &processing, 1, MPI_DOUBLE, MPI_MAX, 0,
           MPI_COMM_WORLD);

MPI_Gatherv(local.data(), localBytes, MPI_UNSIGNED_CHAR,
            rank == 0 ? image.data() : nullptr,
            rank == 0 ? recvcounts.data() : nullptr,
            rank == 0 ? displs.data() : nullptr, MPI_UNSIGNED_CHAR, 0,
            MPI_COMM_WORLD);

if (rank == 0) {
    cv::Mat mat(h, w, CV_8UC3, image.data());
    cv::imwrite(outputFile, mat);
}
```

**Explanation of changes:**
- Setiap proses hanya menghitung baris `[start, end)` dan menuliskan hasilnya ke buffer lokal, bukan ke gambar penuh.
- `MPI_Gatherv` dipakai, bukan `MPI_Gather`, karena jumlah baris tiap rank bisa berbeda ketika `h` tidak habis dibagi `size`.
- Hanya rank 0 yang memiliki gambar penuh dan memanggil `cv::imwrite`.
- Waktu komputasi diambil sebagai maksimum antar-rank karena proses paralel baru selesai ketika rank paling lambat selesai.



## 4. Results and Evaluation

### 4.1 Correctness
Kebenaran diverifikasi dengan membandingkan keluaran serial dan keluaran MPI untuk parameter yang sama. Kedua gambar didekode dengan OpenCV, lalu `src/open-mpi/compare_images.cpp` memeriksa ukuran, tipe, dan kesamaan setiap nilai piksel dengan norma infinity. `src/open-mpi/test_mpi.sh` (dijalankan lewat `make test-mpi`) mencakup:

- `17x5`, `k=64`, `cR=-0.75`, `cI=0.1`, `vW=0.1`, dengan 1, 2, dan 4 proses.
- `11x3`, `k=64`, `cR=-0.75`, `cI=0.1`, `vW=0.1`, dengan 1, 2, dan 4 proses.
- Input numerik yang salah format dan output yang tidak dapat ditulis harus gagal dengan pesan error dan tanpa mencetak ringkasan sukses.

Semua perbandingan piksel pada kasus di atas berhasil. Kedua kasus ukuran sengaja memakai tinggi gambar yang tidak habis dibagi jumlah proses.

Ketujuh test case resmi di `test_cases/TESTCASE.MD` dirender tiga kali secara berurutan per konfigurasi: serial lalu Open MPI 2, 4, dan 8 rank. Setiap gambar MPI dibandingkan dengan gambar serial dari repetisi yang sama melalui `compare_images`; semua 63 pasangan (7 kasus × 3 repetisi × 3 ukuran MPI) identik secara bit-exact setelah dekode:

| Test case | serial vs n=2 | serial vs n=4 | serial vs n=8 |
|-----------|---------------|---------------|---------------|
| `v1_sprint` | identik | identik | identik |
| `v2_resolution` | identik | identik | identik |
| `v3_abyss` | identik | identik | identik |
| `v4_chaos` | identik | identik | identik |
| `v5_needle` | identik | identik | identik |
| `v6_denormal` | identik | identik | identik |
| `v7_universal` | identik | identik | identik |

Bukti rerun (log stdout/stderr, semua gambar, agregat dan runner) tersimpan di [`src/open-mpi/output/run-20261012T1405+0700/`](output/run-20261012T1405+0700/). Berkas pada folder `output/Serial/` dan `output/Parallel/` adalah bukti run terdahulu, tetap dipertahankan dan tidak digunakan untuk tabel terbaru. Contoh dari repetisi pertama:

| Serial Output | Parallel Output (n=4) |
|---------------|-----------------------|
| ![serial](output/run-20261012T1405+0700/v1_sprint/rep-1/v1_sprint-rep1-serial.jpg) | ![mpi n=4](output/run-20261012T1405+0700/v1_sprint/rep-1/v1_sprint-rep1-mpi4.jpg) |

Beberapa test case menghasilkan gambar yang hampir seragam. Hal ini mengikuti parameternya, bukan kesalahan implementasi:

- `v3_abyss` (`cR=0`, `cI=0`, `vW=0.5`) memetakan viewport ke `[-0.25, 0.25]` pada kedua sumbu. Seluruh daerah tersebut berada di dalam *main cardioid*, sehingga setiap piksel langsung ditandai `n=k` oleh pengujian cardioid dan seluruh gambar berwarna hitam.
- Pada keluaran `v2_resolution` dan `v5_needle`, warna menunjukkan banyak piksel dengan hitungan iterasi escape rendah. Ini konsisten dengan loop escape-time pada kode, yang berhenti saat `|z| > 2`; pengamatan ini terbatas pada render dan algoritma yang diuji, bukan klaim geometris umum tentang batas himpunan Mandelbrot.
- `v4_chaos` dan `v6_denormal` merupakan *deep zoom* (`vW = 5e-10` dan `1e-8`) pada titik `(-0.7436438870371587, 0.13182590420531197)`. Pada skala tersebut kontras antar piksel memang rendah; struktur yang terlihat berupa *mini Mandelbrot* kecil di sekitar pusat gambar.



### 4.2 Performance Comparison

Pengukuran berikut adalah median dari 3 run sekuensial per konfigurasi pada perangkat fisik ini, pada 12 Oktober 2026. Angka diambil dari baris `Processing` dan `Output` program (ms); tabel mencantumkan median masing-masing field. **Batas timer kedua program tidak simetris.** Pada serial, `t0` diambil sebelum pemanggilan `mandelbrot()` dan `t1` setelah fungsi mengembalikan gambar; interval `Processing` karenanya mencakup `makeImage()` beserta alokasi dan zero-fill seluruh buffer gambar, serta loop piksel. Pada MPI, buffer `local` tiap rank dan buffer gambar penuh di rank 0 dialokasikan/di-zero-fill sebelum `MPI_Barrier`; `MPI_Wtime` baru dimulai sesudah barrier dan interval lokal hanya mencakup loop komputasi/pengisian piksel, dengan nilai maksimum rank dilaporkan melalui `MPI_Reduce(MPI_MAX)`. `MPI_Init`, parsing argumen dan `MPI_Bcast` terjadi sebelum timer MPI; `MPI_Reduce` dan `MPI_Gatherv` terjadi sesudah timer lokal. `Output` pada kedua program mengukur penulisan JPG saja.

Karena batas ini berbeda, rasio `Processing` di bawah **bukan speedup compute-only yang terisolasi maupun speedup end-to-end**. Khusus `v3_abyss`, median 137 ms serial dibanding 10 ms MPI pada 4 rank menghasilkan rasio 13.70×; perbedaan cakupan alokasi/zero-fill adalah faktor metodologis nyata dalam rasio tersebut, sehingga rasio superlinear tidak dapat dijelaskan hanya sebagai noise resolusi milidetik. Data yang tersimpan tidak mengisolasi kontribusi alokasi dari komputasi, dan tidak membuktikan alokasi sebagai satu-satunya penyebab. `MPI_Init`/broadcast serta reduce/gather berada di luar interval `Processing` yang dibandingkan; karena itu biaya startup/gather tidak dapat dijadikan penyebab langsung naik-turunnya angka `Processing`. `Output` mencakup pembentukan header `cv::Mat` dan pemanggilan `cv::imwrite`. Tabel jumlah `Processing + Output` di bawah hanyalah jumlah dua median terpisah, bukan median durasi keseluruhan proses.

**Perangkat dan toolchain:**
- CPU: 13th Gen Intel(R) Core(TM) i7-13620H, 10 core / 16 hardware threads (6 P-core + 4 E-core), 1 socket; max reported 4.9 GHz.
- RAM: 31 GiB total (19 GiB available when sampled before run); swap 31 GiB.
- OS/kernel: Linux x86_64, `ALIENWARE`, kernel `7.2.9-1-cachyos`.
- Compiler: GCC/G++ 16.2.1; Open MPI 5.0.11; OpenCV 5.0.0 (`opencv5` pkg-config package).
- Build flags exactly from Makefile: `-I/usr/include/opencv5 -std=c++17 -Wall -Wextra -Wpedantic`, OpenCV pkg-config link flags. Serial/comparator use `g++`; MPI uses `mpic++`. No `-O*`, AVX2, CUDA, or profile overrides.
- Single host, native OS, no Docker. All MPI launches used `mpirun --bind-to none --oversubscribe -n N`; binding was disabled to avoid pinning ranks. The host reports 16 online logical CPUs and the largest run used 8 ranks, so the presence of `--oversubscribe` permits launch but does not establish that these runs were actually oversubscribed. Rank placement is unpinned and scheduler placement is not measured. No other benchmark was run concurrently.
- Exact commands, build logs, versions, SHA-256 hashes and run timestamps are recorded in `output/run-20261012T1405+0700/`.
- `verify.py` checks the saved cases, timing logs, aggregates, decoded images and README image links; its pass counts are preserved in `correctness.txt`.
- `Processing + Output` is explicitly the sum of the two displayed medians; it is not a measured total runtime or a sum-of-per-run total.
- To reproduce the measurement, copy `run.py` into a fresh sibling directory under `output/run-.../` and execute it with Python. The runner refuses to write when that directory already contains `run-info.txt`; it never overwrites a completed run.

#### Serial Version
| Test case | Parameters (w×h, k) | Processing median (ms) | Output median (ms) | Processing + Output (ms; sum of medians, not runtime) |
|-----------|----------------------|-----------------------|-------------------|------------------|
| `v1_sprint` | 1024×1024, k=1000 | 347 | 2 | 349 |
| `v2_resolution` | 8192×8192, k=500 | 8181 | 111 | 8292 |
| `v3_abyss` | 2160×2160, k=50000 | 137 | 8 | 145 |
| `v4_chaos` | 2160×2160, k=15000 | 28800 | 8 | 28808 |
| `v5_needle` | 4096×4096, k=20000 | 3385 | 25 | 3410 |
| `v6_denormal` | 2160×2160, k=30000 | 25269 | 8 | 25277 |
| `v7_universal` | 8192×8192, k=20000 | 27071 | 108 | 27179 |

#### Parallel Version (Open MPI)
| Test case | Parameters (w×h, k) | Number of Processes | Processing median (ms) | Output median (ms) | Processing + Output (ms; sum of medians, not runtime) |
|-----------|----------------------|----------------------|-----------------------|-------------------|------------------|
| `v1_sprint` | 1024×1024, k=1000 | 2 | 214 | 2 | 216 |
| `v1_sprint` | 1024×1024, k=1000 | 4 | 136 | 2 | 138 |
| `v1_sprint` | 1024×1024, k=1000 | 8 | 112 | 2 | 114 |
| `v2_resolution` | 8192×8192, k=500 | 2 | 3569 | 116 | 3685 |
| `v2_resolution` | 8192×8192, k=500 | 4 | 2027 | 140 | 2167 |
| `v2_resolution` | 8192×8192, k=500 | 8 | 2041 | 146 | 2187 |
| `v3_abyss` | 2160×2160, k=50000 | 2 | 16 | 6 | 22 |
| `v3_abyss` | 2160×2160, k=50000 | 4 | 10 | 6 | 16 |
| `v3_abyss` | 2160×2160, k=50000 | 8 | 14 | 8 | 22 |
| `v4_chaos` | 2160×2160, k=15000 | 2 | 14709 | 8 | 14717 |
| `v4_chaos` | 2160×2160, k=15000 | 4 | 8064 | 10 | 8074 |
| `v4_chaos` | 2160×2160, k=15000 | 8 | 6941 | 10 | 6951 |
| `v5_needle` | 4096×4096, k=20000 | 2 | 1560 | 27 | 1587 |
| `v5_needle` | 4096×4096, k=20000 | 4 | 837 | 27 | 864 |
| `v5_needle` | 4096×4096, k=20000 | 8 | 759 | 30 | 789 |
| `v6_denormal` | 2160×2160, k=30000 | 2 | 13598 | 8 | 13606 |
| `v6_denormal` | 2160×2160, k=30000 | 4 | 7570 | 9 | 7579 |
| `v6_denormal` | 2160×2160, k=30000 | 8 | 6320 | 10 | 6330 |
| `v7_universal` | 8192×8192, k=20000 | 2 | 15370 | 109 | 15479 |
| `v7_universal` | 8192×8192, k=20000 | 4 | 10700 | 119 | 10819 |
| `v7_universal` | 8192×8192, k=20000 | 8 | 7559 | 123 | 7682 |



### 4.3 Speedup and Efficiency
- **Processing ratio** = median serial `Processing` / median MPI `Processing`
- **Efficiency ratio** = Processing ratio / number of MPI ranks × 100%

Rasio yang ditampilkan adalah `median(serial Processing) / median(MPI Processing)` dan `efficiency = rasio / jumlah rank × 100%`. Karena timer serial memasukkan alokasi/zero-fill gambar sementara timer MPI tidak memasukkannya, angka ini bukan speedup komputasi terisolasi ataupun end-to-end; `Output` juga tidak ikut rumus.

| Test case | Speedup n=2 | Efficiency n=2 | Speedup n=4 | Efficiency n=4 | Speedup n=8 | Efficiency n=8 |
|-----------|-------------|----------------|-------------|----------------|-------------|----------------|
| `v1_sprint` | 1.62x | 81.07% | 2.55x | 63.79% | 3.10x | 38.73% |
| `v2_resolution` | 2.29x | 114.61% | 4.04x | 100.90% | 4.01x | 50.10% |
| `v3_abyss` | 8.56x | 428.13% | 13.70x | 342.50% | 9.79x | 122.32% |
| `v4_chaos` | 1.96x | 97.90% | 3.57x | 89.29% | 4.15x | 51.87% |
| `v5_needle` | 2.17x | 108.49% | 4.04x | 101.11% | 4.46x | 55.75% |
| `v6_denormal` | 1.86x | 92.91% | 3.34x | 83.45% | 4.00x | 49.98% |
| `v7_universal` | 1.76x | 88.06% | 2.53x | 63.25% | 3.58x | 44.77% |

Speedup dihitung dari median `Processing` serial / median `Processing` MPI, dan efisiensi = speedup / jumlah rank × 100%. Tabel lengkap memuat semua pengukuran; `v3_abyss` mempunyai waktu belasan ms sehingga speedup dan efisiensinya sangat peka terhadap granularitas timer dan gangguan sistem, bukan bukti throughput generalizable.



## 5. Discussion

**Median interval `Processing` MPI lebih rendah daripada serial untuk seluruh konfigurasi pada run ini, tetapi batas interval tidak setara.** Dengan mengecualikan `v3_abyss` yang sangat singkat dan sensitif terhadap perbedaan cakupan timer, rasio 8-rank yang tercatat pada kasus lain berkisar 3.10× (`v1_sprint`) hingga 4.46× (`v5_needle`). Ini rasio timer sebagaimana diimplementasikan, bukan bukti speedup compute-only atau waktu total proses.

**Skalabilitas angka `Processing` berbeda menurut kasus.** `v1_sprint`, `v4_chaos`, `v5_needle`, `v6_denormal`, dan `v7_universal` mencatat median interval MPI yang turun dari 2 ke 4 ke 8 rank. Pada `v2_resolution`, 8 rank sedikit lebih lambat dari 4 rank; `v3_abyss` juga memburuk dari 4 ke 8 rank dan memiliki interval sangat singkat. Alokasi yang berada di luar interval MPI, kerja piksel, dan variasi sistem merupakan faktor yang dapat mempengaruhi hasil, tetapi pengukuran ini tidak mengisolasi penyebabnya. Overhead startup MPI dan gather berada di luar timer `Processing`, sehingga tidak dikemukakan sebagai penyebab langsung tren angka itu.

**Efisiensi di atas 100% muncul pada beberapa rasio.** Nilai tersebut berasal dari rasio timer yang cakupannya berbeda, bukan efisiensi komputasi perangkat yang diukur dengan profiler. Pada `v3_abyss` (137 ms serial, 10–16 ms MPI), perbedaan inclusion alokasi/zero-fill nyata secara struktural dan resolusi milidetik juga penting; tidak ada pengukuran terpisah yang dapat menentukan kontribusi masing-masing.

**Pembagian baris kontigu membuat beban antar-rank tidak selalu sama.** Waktu `Processing` yang dilaporkan adalah `MPI_Reduce` dengan `MPI_MAX`, sehingga selalu ditentukan oleh rank yang paling lambat. Biaya per piksel sendiri sangat bervariasi: piksel di dalam cardioid atau bulb dilewati tanpa iterasi, piksel jauh di luar himpunan escape dalam beberapa iterasi, sedangkan piksel di dekat batas himpunan dapat berjalan sampai `k` iterasi. Ketika piksel mahal terkonsentrasi pada sebagian baris, rank yang kebagian baris tersebut menahan waktu total. Pembagian baris secara bergantian (cyclic) atau skema master-worker dinamis berpotensi memeratakan beban lebih baik, namun tidak diterapkan pada tugas ini.

**`Output` dan end-to-end tidak masuk ke rumus rasio.** Median `Output` MPI untuk `v7_universal` berada pada 109–123 ms, dekat dengan serial 108 ms; jumlah yang tampak pada kolom gabungan hanya penjumlahan median terpisah, bukan durasi aktual satu proses.

## 6. Conclusion

Paralelisasi Mandelbrot dengan Open MPI pada tugas ini dilakukan dengan membagi baris gambar secara kontigu ke setiap rank, menyebarkan parameter melalui `MPI_Bcast`, mengumpulkan hasil dengan `MPI_Gatherv`, serta menyisakan penulisan JPG sepenuhnya pada rank 0. Implementasi hanya memakai proses Open MPI tanpa multithreading, sesuai ketentuan tugas kecil 1.

Dari sisi kebenaran, 63 pasangan gambar dari tujuh kasus resmi, tiga repetisi, dan 2/4/8 rank identik bit-exact setelah dekode. `make test-mpi` juga lulus untuk kasus sintetis dan input tidak valid.

Dari sisi kinerja, median `Processing` MPI lebih rendah daripada serial pada konfigurasi yang diuji, tetapi timer tidak simetris: serial memasukkan alokasi dan zero-fill gambar, sedangkan MPI mengalokasikan buffer sebelum timer. Rasio yang dihitung karenanya tidak mewakili speedup compute-only maupun end-to-end. Dengan mengecualikan `v3_abyss` yang sangat singkat, rasio 8-rank pada enam kasus lain berkisar 3.10×–4.46×; hasil ini hanya mendeskripsikan timer yang diimplementasikan pada perangkat ini.

Kesimpulan kuantitatif dibatasi oleh perbedaan batas timer, sehingga hasil ini tidak mengukur percepatan end-to-end. Implementasi membagi baris kontigu dan waktu MPI yang dilaporkan mengikuti rank paling lambat; pengukuran saat ini tidak memisahkan overhead komunikasi atau ketidakseimbangan beban sebagai penyebab variasi hasil.



## 7. Additional Notes (Optional)
- Pewarnaan memakai palet kelompok bernama "Ember": lima titik warna RGB berjarak sama, `(5,5,30)`, `(120,20,110)`, `(230,80,40)`, `(255,200,60)`, dan `(255,255,220)`, dengan interpolasi linear terhadap nilai `t` hasil smoothing. Piksel yang tidak pernah escape berwarna hitam. Palet yang sama dipakai oleh versi serial.
- Koordinat imajiner piksel dihitung dengan `ci = cI + vH/2 - ((y + 0.5) / h) * vH` dengan `vH = vW * h / w`, baik pada versi serial maupun Open MPI. Gambar template di `test_cases/examples/` berasal dari generator terdahulu; uji kebenaran pada laporan ini membandingkan keluaran Open MPI terhadap baseline serial saat ini.
- Kompilasi tidak memakai flag optimasi compiler (`-O1`, `-O2`, dan sejenisnya).



## 8. References
1. *IF3130 - Tugas Kecil Sistem Paralel dan Terdistribusi 2026* (dokumen spesifikasi tugas), definisi pengukuran `Processing` dan `Output` serta rumus pemetaan piksel.
2. `src/open-mpi/mpi.cpp`, implementasi pembagian baris, perhitungan Mandelbrot, pengukuran waktu, `MPI_Reduce`, `MPI_Gatherv`, dan penulisan JPG.
3. `src/open-mpi/test_mpi.sh` dan `src/open-mpi/compare_images.cpp`, prosedur pengujian dan pembandingan piksel hasil dekode.
4. Open MPI Documentation, https://docs.open-mpi.org/
5. OpenCV Documentation, https://docs.opencv.org/



## 9. How to Run
Prasyarat: compiler C++17, GNU Make, `pkg-config`, Open MPI, dan OpenCV (modul core dan imgcodecs).

Makefile mendeteksi paket OpenCV secara otomatis (`opencv4` bila tersedia, jika tidak `opencv5`). Untuk memaksa paket tertentu, tambahkan `OPENCV_PKG=<nama-paket>`.

Build serial dan Open MPI:

```bash
make build
make mpi
```

Jalankan pengujian correctness:

```bash
make test-mpi
```

Jalankan versi serial:

```bash
./src/serial/serial <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Jalankan versi Open MPI pada satu host dengan empat proses:

```bash
mpirun --bind-to none --oversubscribe -n 4 ./src/open-mpi/mpi <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Jalankan versi Open MPI dengan hostfile (`hostfile` berisi host yang dapat diakses oleh Open MPI):

```bash
mpirun --hostfile hostfile ./src/open-mpi/mpi <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

### Cluster Open MPI dengan Docker Compose
Folder `src/open-mpi/docker/` berisi `Dockerfile`, `docker-compose.yml`, dan skrip `cluster.sh` untuk membuat cluster lokal berisi 1 sampai 8 container (node). Setiap node menjalankan `sshd`, memiliki batas CPU sendiri, dan memasang repository di `/work`, sehingga path binary sama di semua node. Prasyarat: Docker dengan Docker Compose.

Deployment container berbeda dari pengukuran native satu-host pada bagian
hasil: tabel 63 perbandingan resmi tersebut tidak dijalankan di Docker. Untuk
menjalankan satu rank pada masing-masing empat container di satu perangkat
fisik, beri tiap container satu CPU/slot. Helper menulis `slots=1` untuk setiap
node; empat proses dengan empat slot menempatkan satu proses per container.
Cluster Compose ini mensimulasikan node terpisah, bukan empat perangkat fisik.
Smoke check empat-container terpisah (render kecil dan pembandingan dengan
serial container) tercatat di
[`output/deployment/four-containers.txt`](output/deployment/four-containers.txt);
ini bukti deployment/correctness, bukan benchmark kinerja.

Jalankan dari folder `src/open-mpi/docker/`:

```bash
bash cluster.sh up <nodes> [cpus]      # membangun image, menyalakan node, menulis hostfile
bash cluster.sh compile                # kompilasi serial dan mpi di dalam cluster
bash cluster.sh run <np> <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
bash cluster.sh shell                  # shell di node1
bash cluster.sh down                   # menghentikan dan menghapus container
```

Contoh empat container, satu rank per container, pada input sintetis kecil
(jalankan dari folder helper seperti di atas; path output relatif terhadap root
repository):

```bash
bash cluster.sh up 4 1
bash cluster.sh compile
bash cluster.sh run 4 17 5 64 -0.75 0.1 0.1 src/open-mpi/output/deployment/four-containers.jpg > src/open-mpi/output/deployment/four-containers.txt
```

Helper menggunakan hostfile dengan `slots` sama dengan jumlah CPU per node.
Dengan empat node dan satu slot tiap node, `run 4` memerlukan tepat satu rank
per node. Helper tidak menerima opsi mapping tambahan; Open MPI yang
mendukungnya juga dapat dipanggil eksplisit dari node1 sebagai
`mpirun --map-by ppr:1:node --hostfile src/open-mpi/docker/hostfile -n 4
./src/open-mpi/mpi ...`. Jalankan `bash cluster.sh down` hanya untuk cluster
yang dimulai sendiri.
