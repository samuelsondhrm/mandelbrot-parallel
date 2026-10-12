# Parallelization Report — Mandelbrot Set Plotting with OpenMP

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

1. [Introduction](#1-introduction)
2. [Theory: Parallelizable Operations](#2-theory-parallelizable-operations)
3. [Code Changes and Implementation](#3-code-changes-and-implementation)
4. [Results and Evaluation](#4-results-and-evaluation)
5. [Discussion](#5-discussion)
6. [Conclusion](#6-conclusion)
7. [Additional Notes](#7-additional-notes)
8. [References](#8-references)
9. [How to Run](#9-how-to-run)

## 1. Introduction

Program memetakan setiap piksel ke bidang kompleks, menghitung iterasi escape-time Mandelbrot, lalu memberi warna dan menulis JPG. Program tidak menerima gambar masukan. Tugas kecil ini memparalelkan perhitungan piksel dengan OpenMP pada satu proses dengan memori bersama. Algoritma dan palet warna mengikuti versi serial agar hasil kedua program dapat dibandingkan langsung.

## 2. Theory: Parallelizable Operations

- Perhitungan satu piksel hanya memakai koordinatnya dan parameter `w`, `h`, `k`, `cR`, `cI`, serta `vW`. Tidak ada ketergantungan antar-piksel.
- Pengujian cardioid/bulb, iterasi escape-time, dan pewarnaan dilakukan di dalam loop piksel, sehingga semuanya ikut dikerjakan oleh thread OpenMP.
- Tiap baris ditugaskan ke tepat satu thread. Setiap thread menulis piksel pada baris miliknya ke buffer gambar bersama; tidak diperlukan lock karena lokasi tulis tidak bertumpang tindih.
- `saveJPG` dilakukan setelah seluruh loop selesai. OpenCV hanya dipanggil satu kali oleh thread utama untuk menulis gambar.
- Beban tiap baris tidak seragam: beberapa piksel keluar dalam sedikit iterasi, sebagian mencapai batas `k`, dan sebagian dapat dilewati oleh pemeriksaan cardioid/bulb.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

`src/open_mp/mp.cpp` mempertahankan loop piksel dan rumus versi serial, lalu memberi direktif `#pragma omp parallel for schedule(dynamic, 1)` pada loop baris. Runtime OpenMP membagikan satu baris setiap kali kepada thread yang siap. Strategi ini membantu ketika biaya komputasi berbeda antarbaris, tanpa menambah buffer per-thread atau tahap penggabungan hasil. Jumlah thread ditentukan lewat `OMP_NUM_THREADS`.

Waktu `Processing` diukur dari sebelum pemanggilan `mandelbrot` sampai semua thread selesai dan fungsi mengembalikan gambar. Ini mencakup pembentukan buffer, pembuatan dan sinkronisasi thread, serta komputasi piksel. Waktu `Output` hanya mencakup `saveJPG`. Keduanya dilaporkan dalam milidetik seperti versi serial.

### 3.2 Code Modifications

**Before (serial):**

```cpp
for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
        // hitung warna piksel (x, y)
        out.at(x, y, 2) = r;
        out.at(x, y, 1) = g;
        out.at(x, y, 0) = b;
    }
}
```

**After (OpenMP):**

```cpp
#pragma omp parallel for schedule(dynamic, 1)
for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
        // perhitungan dan penulisan piksel yang sama dengan versi serial
        out.at(x, y, 2) = r;
        out.at(x, y, 1) = g;
        out.at(x, y, 0) = b;
    }
}
```

Seluruh variabel `cr`, `ci`, `n`, `zr`, `zi`, dan warna dibuat di dalam loop, sehingga setiap iterasi memiliki nilai sendiri. Buffer `out` dibagi antarthread dan setiap baris hanya ditulis sekali. Tidak ada proses terpisah atau komunikasi MPI pada implementasi ini. Makefile menyediakan target `make openmp` dengan `-fopenmp`, tanpa flag optimasi compiler.

## 4. Results and Evaluation

### 4.1 Correctness

Ketujuh parameter resmi di `test_cases/TESTCASE.MD` dijalankan pada serial dan OpenMP dengan 2, 4, dan 8 thread. Setiap pasangan JPG didekode dengan OpenCV dan dibandingkan pada ukuran, tipe, serta setiap nilai piksel menggunakan `src/open-mpi/compare_images.cpp`. Hasil dan log tersimpan di `output/Serial/` dan `output/Parallel/`.

| Test case | 2 thread | 4 thread | 8 thread |
|-----------|----------|----------|----------|
| `v1_sprint` | identik | identik | identik |
| `v2_resolution` | identik | identik | identik |
| `v3_abyss` | identik | identik | identik |
| `v4_chaos` | identik | identik | identik |
| `v5_needle` | identik | identik | identik |
| `v6_denormal` | identik | identik | identik |
| `v7_universal` | identik | identik | identik |

| Serial Output | OpenMP Output (4 thread) |
|---------------|--------------------------|
| ![serial](output/Serial/v1_sprint_serial.jpg) | ![openmp](output/Parallel/v1_sprint_4_par.jpg) |

### 4.2 Performance Comparison

Setiap nilai di bawah adalah satu pengukuran dari laporan `Processing` dan `Output` program, pada perangkat fisik yang sama. Pengukuran dilakukan berurutan: serial, lalu OpenMP 2, 4, dan 8 thread untuk setiap test case. Karena hanya satu kali pengukuran per konfigurasi, angka ini menunjukkan hasil percobaan tersebut, bukan estimasi rerata.

**Perangkat:** Intel Core i7-13620H, 10 core / 16 logical CPU, RAM 31 GiB, Linux x86_64. Program dikompilasi dengan GCC 16.2.1 dan OpenCV 5 tanpa `-O1`, `-O2`, atau flag optimasi lain.

#### Serial Version

| Test case | Processing (ms) | Output (ms) | Total (ms) |
|-----------|----------------:|------------:|-----------:|
| `v1_sprint` | 343 | 2 | 345 |
| `v2_resolution` | 8072 | 111 | 8183 |
| `v3_abyss` | 125 | 7 | 132 |
| `v4_chaos` | 26892 | 9 | 26901 |
| `v5_needle` | 3155 | 25 | 3180 |
| `v6_denormal` | 25586 | 8 | 25594 |
| `v7_universal` | 26058 | 97 | 26155 |

#### Parallel Version (OpenMP)

| Test case | Threads | Processing (ms) | Output (ms) | Total (ms) |
|-----------|--------:|----------------:|------------:|-----------:|
| `v1_sprint` | 2 | 173 | 2 | 175 |
| `v1_sprint` | 4 | 116 | 2 | 118 |
| `v1_sprint` | 8 | 66 | 2 | 68 |
| `v2_resolution` | 2 | 4392 | 105 | 4497 |
| `v2_resolution` | 4 | 2400 | 106 | 2506 |
| `v2_resolution` | 8 | 1488 | 114 | 1602 |
| `v3_abyss` | 2 | 68 | 7 | 75 |
| `v3_abyss` | 4 | 36 | 8 | 44 |
| `v3_abyss` | 8 | 22 | 8 | 30 |
| `v4_chaos` | 2 | 13604 | 11 | 13615 |
| `v4_chaos` | 4 | 7778 | 6 | 7784 |
| `v4_chaos` | 8 | 4506 | 7 | 4513 |
| `v5_needle` | 2 | 1817 | 29 | 1846 |
| `v5_needle` | 4 | 992 | 29 | 1021 |
| `v5_needle` | 8 | 732 | 35 | 767 |
| `v6_denormal` | 2 | 12508 | 6 | 12514 |
| `v6_denormal` | 4 | 6979 | 7 | 6986 |
| `v6_denormal` | 8 | 4156 | 7 | 4163 |
| `v7_universal` | 2 | 13639 | 95 | 13734 |
| `v7_universal` | 4 | 7717 | 95 | 7812 |
| `v7_universal` | 8 | 4603 | 100 | 4703 |

### 4.3 Speedup and Efficiency

Speedup dihitung dari `Processing` serial dibagi `Processing` OpenMP. Efficiency adalah speedup dibagi jumlah thread. Waktu `Output` tidak ikut dalam pembagian karena penyimpanan JPG tetap serial.

| Test case | Speedup 2 | Efficiency 2 | Speedup 4 | Efficiency 4 | Speedup 8 | Efficiency 8 |
|-----------|----------:|-------------:|----------:|-------------:|----------:|-------------:|
| `v1_sprint` | 1.98x | 0.99 | 2.96x | 0.74 | 5.20x | 0.65 |
| `v2_resolution` | 1.84x | 0.92 | 3.36x | 0.84 | 5.42x | 0.68 |
| `v3_abyss` | 1.84x | 0.92 | 3.47x | 0.87 | 5.68x | 0.71 |
| `v4_chaos` | 1.98x | 0.99 | 3.46x | 0.86 | 5.97x | 0.75 |
| `v5_needle` | 1.74x | 0.87 | 3.18x | 0.80 | 4.31x | 0.54 |
| `v6_denormal` | 2.05x | 1.02 | 3.67x | 0.92 | 6.16x | 0.77 |
| `v7_universal` | 1.91x | 0.96 | 3.38x | 0.84 | 5.66x | 0.71 |

## 5. Discussion

Seluruh konfigurasi yang diukur lebih cepat daripada serial pada bagian `Processing`. Pada 8 thread, speedup berkisar 4.31x (`v5_needle`) sampai 6.16x (`v6_denormal`). Pengukuran ini menunjukkan pembagian baris dapat memanfaatkan beberapa core untuk beban komputasi yang ada. Namun, efisiensi pada 8 thread tetap di bawah 1 karena penambahan thread tidak mengurangi kerja total secara proporsional.

Penjadwalan dinamis dipilih karena biaya baris dapat berbeda besar. Piksel di dalam cardioid/bulb langsung berwarna hitam, sedangkan piksel dekat batas fraktal dapat menjalankan banyak iterasi. Thread yang selesai lebih awal dapat mengambil baris berikutnya. Pengukuran ini tidak membandingkan `schedule(dynamic, 1)` dengan penjadwalan statis; manfaat relatif kedua strategi masih memerlukan percobaan terpisah.

`v3_abyss` hanya memerlukan 125 ms pada serial karena seluruh gambar masuk cardioid. Pada 8 thread `Processing` menjadi 22 ms, tetapi `Output` masih 8 ms. Untuk pekerjaan yang singkat, pembentukan dan sinkronisasi thread menjadi bagian lebih besar dari total waktu. Pada gambar 8192×8192, penulisan JPG tetap sekitar 95–114 ms dan tidak berubah mengikuti jumlah thread secara sistematis. Perbedaan kecil antarbaris pengukuran dapat dipengaruhi kondisi sistem karena setiap konfigurasi hanya dijalankan sekali.

## 6. Conclusion

OpenMP memparalelkan perhitungan Mandelbrot per baris pada satu proses dan satu buffer gambar bersama. Semua 21 gambar OpenMP dari tujuh test case dan tiga jumlah thread identik secara piksel dengan versi serial. Pada perangkat yang digunakan, `Processing` dengan 2, 4, maupun 8 thread lebih cepat daripada serial pada seluruh test case; speedup tertinggi yang tercatat adalah 6.16x pada `v6_denormal` dengan 8 thread. Penulisan JPG tetap serial dan dilaporkan terpisah sebagai `Output`.

## 7. Additional Notes

- Palet "Ember" yang dipakai serial tetap digunakan: lima titik warna `(5,5,30)`, `(120,20,110)`, `(230,80,40)`, `(255,200,60)`, dan `(255,255,220)` dengan interpolasi linear. Piksel yang tidak escape berwarna hitam.
- Pemetaan koordinat imajiner memakai rumus serial yang telah dikoreksi dalam spesifikasi tugas: `ci = cI + vH/2 - ((y + 0.5) / h) * vH`. Gambar contoh bawaan di `test_cases/examples/` dibuat sebelum koreksi tersebut, sehingga pembanding kebenaran adalah keluaran serial yang dihasilkan saat ini.
- Pada `v3_abyss`, seluruh viewport masuk ke main cardioid dan gambar berwarna hitam. Kasus ini tetap diukur dan dibandingkan, tetapi waktu komputasinya singkat karena iterasi escape-time dilewati.

## 8. References

1. *IF3130 - Tugas Kecil Sistem Paralel dan Terdistribusi 2026*, bagian V, VIII, dan IX.
2. `src/serial/serial.cpp`, algoritma dan pemetaan piksel acuan.
3. `src/open_mp/mp.cpp`, implementasi OpenMP.
4. [OpenMP Specification](https://www.openmp.org/specifications/) dan [OpenCV Documentation](https://docs.opencv.org/).

## 9. How to Run

Prasyarat: compiler C++17 dengan OpenMP, GNU Make, `pkg-config`, dan OpenCV. Dari root repository:

```bash
make build openmp
./src/serial/serial 1024 1024 1000 -0.75 0.1 0.1 serial.jpg > serial.txt
OMP_NUM_THREADS=4 ./src/open_mp/mp 1024 1024 1000 -0.75 0.1 0.1 openmp.jpg > openmp.txt
```

Argumen program adalah `<w> <h> <k> <cR> <cI> <vW> <output.jpg>`. Ubah `OMP_NUM_THREADS` untuk memilih jumlah thread. `OMP_NUM_THREADS=1` menjalankan loop yang sama dalam satu thread OpenMP, sedangkan program `serial` tetap menjadi baseline. Jalankan `src/open-mpi/compare_images serial.jpg openmp.jpg` setelah membangun pembanding dengan `make src/open-mpi/compare_images` untuk mengecek gambar hasil dekode.

Untuk tes ulang otomatis pada kasus `v1_sprint`, tinggi gambar ganjil, serta input dan output tidak valid, jalankan `make test-openmp` dari root repository. Skrip merender ulang gambar di direktori sementara dan membandingkan hasil dekode serial/OpenMP dengan 1, 2, dan 4 thread; artefak benchmark 7 kasus di atas tidak ditimpa.
