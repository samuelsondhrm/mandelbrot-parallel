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

Jumlah proses yang diuji pada verifikasi correctness: 1, 2, dan 4.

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

Selain kasus sintetis di atas, ketujuh test case pada `test_cases/TESTCASE.MD` juga dirender dengan versi serial dan versi Open MPI pada 2, 4, dan 8 proses, lalu dibandingkan piksel demi piksel dengan `compare_images`. Seluruh 21 pasangan (7 test case x 3 jumlah proses) identik secara bit-exact terhadap keluaran serialnya:

| Test case | serial vs n=2 | serial vs n=4 | serial vs n=8 |
|-----------|---------------|---------------|---------------|
| `v1_sprint` | identik | identik | identik |
| `v2_resolution` | identik | identik | identik |
| `v3_abyss` | identik | identik | identik |
| `v4_chaos` | identik | identik | identik |
| `v5_needle` | identik | identik | identik |
| `v6_denormal` | identik | identik | identik |
| `v7_universal` | identik | identik | identik |

Berkas keluaran lengkap tersimpan pada `src/open-mpi/output/Serial/` dan `src/open-mpi/output/Parallel/`. Contoh perbandingan visual untuk `v1_sprint`:

| Serial Output | Parallel Output (n=4) |
|---------------|-----------------------|
| ![serial](output/Serial/v1_sprint_serial.jpg) | ![mpi n=4](output/Parallel/v1_sprint_4_par.jpg) |

Beberapa test case menghasilkan gambar yang hampir seragam. Hal ini mengikuti parameternya, bukan kesalahan implementasi:

- `v3_abyss` (`cR=0`, `cI=0`, `vW=0.5`) memetakan viewport ke `[-0.25, 0.25]` pada kedua sumbu. Seluruh daerah tersebut berada di dalam *main cardioid*, sehingga setiap piksel langsung ditandai `n=k` oleh pengujian cardioid dan seluruh gambar berwarna hitam.
- `v2_resolution` (`cR=1.0`) memetakan sumbu riil ke `[0.75, 1.25]`. Himpunan Mandelbrot tidak pernah melewati `0.25` pada sumbu riil, sehingga seluruh piksel escape dengan cepat dan menghasilkan gradien yang sangat halus.
- `v5_needle` (`cR=0.275`, `vW=0.005`) memetakan sumbu riil ke `[0.2725, 0.2775]`, tepat di sebelah kanan *cusp* cardioid pada `0.25`, sehingga seluruh piksel juga berada di luar himpunan.
- `v4_chaos` dan `v6_denormal` merupakan *deep zoom* (`vW = 5e-10` dan `1e-8`) pada titik `(-0.7436438870371587, 0.13182590420531197)`. Pada skala tersebut kontras antar piksel memang rendah; struktur yang terlihat berupa *mini Mandelbrot* kecil di sekitar pusat gambar.



### 4.2 Performance Comparison

Seluruh pengukuran di bawah diambil dari keluaran program sendiri (baris `Processing` dan `Output` yang dicetak ke stdout), satu kali pengukuran per baris, dan seluruhnya dijalankan pada perangkat fisik yang sama sesuai ketentuan spesifikasi bagian IX. Berkas mentahnya tersimpan pada `src/open-mpi/output/Serial/*.txt` dan `src/open-mpi/output/Parallel/*.txt`.

**Spesifikasi Perangkat (host):**
- CPU: Intel(R) Core(TM) Ultra 5 125H - 14 core (4 P-core + 8 E-core + 2 LP E-core), 18 thread, up to 4.5 GHz
- RAM: 15.22 GiB
- Sistem Operasi: Arch Linux x86_64

**Konfigurasi Node Open MPI:**
- Platform: Docker Compose (container Ubuntu 24.04, dijalankan lewat `src/open-mpi/docker/cluster.sh`)
- Jumlah node: 8 container (`node1`–`node8`), tiap node dibatasi 1 CPU (`cluster.sh up 8 1`)
- Jaringan: Docker Compose internal network, SSH antar-container tanpa password
- Hostfile: `node1 slots=1` s.d. `node8 slots=1`
- np=2 → node1–node2 (1 proses/node)
- np=4 → node1–node4 (1 proses/node)
- np=8 → node1–node8 (1 proses/node)

#### Serial Version
| Test case | Parameters (w×h, k) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|-----------|----------------------|-----------------------|-------------------|------------------|
| `v1_sprint` | 1024×1024, k=1000 | 417 | 4 | 421 |
| `v2_resolution` | 8192×8192, k=500 | 6734 | 96 | 6830 |
| `v3_abyss` | 2160×2160, k=50000 | 141 | 9 | 150 |
| `v4_chaos` | 2160×2160, k=15000 | 24830 | 8 | 24838 |
| `v5_needle` | 4096×4096, k=20000 | 4019 | 33 | 4052 |
| `v6_denormal` | 2160×2160, k=30000 | 24421 | 8 | 24429 |
| `v7_universal` | 8192×8192, k=20000 | 26287 | 97 | 26384 |

#### Parallel Version (Open MPI)
| Test case | Parameters (w×h, k) | Number of Processes | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|-----------|----------------------|----------------------|-----------------------|-------------------|------------------|
| `v1_sprint` | 1024×1024, k=1000 | 2 | 293 | 3 | 296 |
| `v1_sprint` | 1024×1024, k=1000 | 4 | 178 | 3 | 181 |
| `v1_sprint` | 1024×1024, k=1000 | 8 | 159 | 6 | 165 |
| `v2_resolution` | 8192×8192, k=500 | 2 | 3352 | 95 | 3447 |
| `v2_resolution` | 8192×8192, k=500 | 4 | 1821 | 95 | 1916 |
| `v2_resolution` | 8192×8192, k=500 | 8 | 1669 | 101 | 1770 |
| `v3_abyss` | 2160×2160, k=50000 | 2 | 52 | 9 | 61 |
| `v3_abyss` | 2160×2160, k=50000 | 4 | 21 | 13 | 34 |
| `v3_abyss` | 2160×2160, k=50000 | 8 | 26 | 21 | 47 |
| `v4_chaos` | 2160×2160, k=15000 | 2 | 12410 | 8 | 12418 |
| `v4_chaos` | 2160×2160, k=15000 | 4 | 8089 | 9 | 8098 |
| `v4_chaos` | 2160×2160, k=15000 | 8 | 4826 | 8 | 4834 |
| `v5_needle` | 4096×4096, k=20000 | 2 | 1674 | 24 | 1698 |
| `v5_needle` | 4096×4096, k=20000 | 4 | 1173 | 25 | 1198 |
| `v5_needle` | 4096×4096, k=20000 | 8 | 820 | 56 | 876 |
| `v6_denormal` | 2160×2160, k=30000 | 2 | 11704 | 8 | 11712 |
| `v6_denormal` | 2160×2160, k=30000 | 4 | 6260 | 8 | 6268 |
| `v6_denormal` | 2160×2160, k=30000 | 8 | 4726 | 17 | 4743 |
| `v7_universal` | 8192×8192, k=20000 | 2 | 13746 | 100 | 13846 |
| `v7_universal` | 8192×8192, k=20000 | 4 | 8696 | 105 | 8801 |
| `v7_universal` | 8192×8192, k=20000 | 8 | 6569 | 231 | 6800 |



### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time
- **Efficiency** = Speedup / Number of Processes

Perhitungan memakai waktu `Processing`, karena bagian itulah yang diparalelkan. Waktu `Output` tidak diikutkan karena penulisan JPG hanya dilakukan oleh rank 0 dan tidak diparalelkan.

| Test case | Speedup n=2 | Efficiency n=2 | Speedup n=4 | Efficiency n=4 | Speedup n=8 | Efficiency n=8 |
|-----------|-------------|----------------|-------------|----------------|-------------|----------------|
| `v1_sprint` | 1.42x | 0.71 | 2.34x | 0.59 | 2.62x | 0.33 |
| `v2_resolution` | 2.01x | 1.00 | 3.70x | 0.92 | 4.03x | 0.50 |
| `v3_abyss` | 2.71x | 1.36 | 6.71x | 1.68 | 5.42x | 0.68 |
| `v4_chaos` | 2.00x | 1.00 | 3.07x | 0.77 | 5.15x | 0.64 |
| `v5_needle` | 2.40x | 1.20 | 3.43x | 0.86 | 4.90x | 0.61 |
| `v6_denormal` | 2.09x | 1.04 | 3.90x | 0.98 | 5.17x | 0.65 |
| `v7_universal` | 1.91x | 0.96 | 3.02x | 0.76 | 4.00x | 0.50 |

Seluruh test case mengalami percepatan pada setiap jumlah proses yang diuji. Speedup tertinggi tercatat pada `v3_abyss` di 4 proses (6.71x) dan pada `v6_denormal` di 8 proses (5.17x), sedangkan yang terendah pada `v1_sprint` di 2 proses (1.42x).



## 5. Discussion

**Percepatan tercapai pada seluruh test case, tetapi efisiensinya menurun seiring bertambahnya proses.** Pada 2 proses efisiensi berkisar 0.71 sampai 1.36, pada 4 proses 0.59 sampai 1.68, dan pada 8 proses turun menjadi 0.33 sampai 0.68. Pola menurun ini wajar untuk dekomposisi data statis: jumlah kerja komputasi tetap, sementara biaya `MPI_Init`, `MPI_Bcast`, `MPI_Barrier`, `MPI_Reduce`, dan `MPI_Gatherv` bertambah seiring jumlah proses.

**Ukuran beban kerja menentukan seberapa jauh penambahan proses masih menguntungkan.** Test case dengan waktu serial besar (`v4_chaos` 24830 ms, `v6_denormal` 24421 ms, `v7_universal` 26287 ms) menunjukkan percepatan yang konsisten naik dari 2 ke 8 proses. Sebaliknya `v1_sprint` yang waktu serialnya hanya 417 ms berhenti membaik: dari 4 proses (178 ms) ke 8 proses (159 ms) perbaikannya hanya 19 ms, karena waktu komputasi sudah sebanding dengan overhead komunikasi.

**`v3_abyss` justru melambat ketika proses ditambah dari 4 ke 8** (21 ms menjadi 26 ms). Test case ini memiliki waktu serial paling kecil (141 ms) karena seluruh viewport-nya berada di dalam main cardioid, sehingga setiap piksel langsung ditandai `n=k` tanpa menjalankan iterasi escape-time sama sekali. Pada skala puluhan milidetik, overhead penyiapan proses dan pengumpulan hasil sudah lebih besar daripada penghematan komputasinya. Karena itu angka `v3_abyss` kurang tepat dijadikan ukuran kualitas paralelisasi, meskipun tetap dilaporkan apa adanya.

**Beberapa konfigurasi mencatat efisiensi di atas 1** (`v3_abyss` 1.36 pada 2 proses dan 1.68 pada 4 proses, `v5_needle` 1.20 pada 2 proses, `v6_denormal` 1.04 pada 2 proses). Dugaan penyebabnya adalah efek cache: setiap proses hanya menyentuh sebagian baris gambar sehingga working set per proses mengecil dan lebih sering hit di cache, dibandingkan satu proses serial yang menyapu seluruh gambar. Dugaan ini belum diverifikasi lewat pengukuran cache miss, dan khusus untuk `v3_abyss` angka tersebut juga rentan terhadap noise karena waktunya sangat kecil.

**Pembagian baris kontigu membuat beban antar-rank tidak selalu sama.** Waktu `Processing` yang dilaporkan adalah `MPI_Reduce` dengan `MPI_MAX`, sehingga selalu ditentukan oleh rank yang paling lambat. Biaya per piksel sendiri sangat bervariasi: piksel di dalam cardioid atau bulb dilewati tanpa iterasi, piksel jauh di luar himpunan escape dalam beberapa iterasi, sedangkan piksel di dekat batas himpunan dapat berjalan sampai `k` iterasi. Ketika piksel mahal terkonsentrasi pada sebagian baris, rank yang kebagian baris tersebut menahan waktu total. Pembagian baris secara bergantian (cyclic) atau skema master-worker dinamis berpotensi memeratakan beban lebih baik, namun tidak diterapkan pada tugas ini.

**Waktu `Output` tidak ikut diparalelkan dan umumnya kecil.** Penulisan JPG hanya dilakukan rank 0 sesuai spesifikasi. Pada test case beresolusi besar waktunya tercatat naik seiring jumlah proses, misalnya `v7_universal` dari 97 ms pada serial menjadi 231 ms pada 8 proses. Karena penulisan file tetap dikerjakan satu proses, kenaikan ini tidak berasal dari pembagian kerja dan lebih mungkin berasal dari kondisi sistem saat pengukuran. Nilainya tetap jauh lebih kecil dibandingkan waktu `Processing`, sehingga tidak mengubah kesimpulan mengenai speedup.

## 6. Conclusion

Paralelisasi Mandelbrot dengan Open MPI pada tugas ini dilakukan dengan membagi baris gambar secara kontigu ke setiap rank, menyebarkan parameter melalui `MPI_Bcast`, mengumpulkan hasil dengan `MPI_Gatherv`, serta menyisakan penulisan JPG sepenuhnya pada rank 0. Implementasi hanya memakai proses Open MPI tanpa multithreading, sesuai ketentuan tugas kecil 1.

Dari sisi kebenaran, keluaran versi Open MPI identik secara bit-exact dengan keluaran versi serial pada seluruh 21 kombinasi pengujian (7 test case dengan 2, 4, dan 8 proses), serta pada kasus sintetis yang tinggi gambarnya tidak habis dibagi jumlah proses.

Dari sisi kinerja, seluruh test case mengalami percepatan dibandingkan versi serial. Percepatan terbaik dicapai pada test case dengan beban komputasi besar, yaitu `v6_denormal` 5.17x, `v4_chaos` 5.15x, dan `v5_needle` 4.90x pada 8 proses. Sebaliknya test case dengan waktu serial sangat kecil seperti `v3_abyss` dan `v1_sprint` mencapai titik jenuh lebih awal, bahkan `v3_abyss` melambat saat proses ditambah dari 4 ke 8.

Kesimpulannya, dekomposisi baris kontigu sudah efektif untuk beban kerja yang cukup besar, sedangkan keterbatasannya muncul pada beban kerja kecil (overhead komunikasi menjadi dominan) dan pada distribusi biaya piksel yang tidak merata (waktu ditentukan rank paling lambat).



## 7. Additional Notes (Optional)
- Pewarnaan memakai palet kelompok bernama "Ember": lima titik warna RGB berjarak sama, `(5,5,30)`, `(120,20,110)`, `(230,80,40)`, `(255,200,60)`, dan `(255,255,220)`, dengan interpolasi linear terhadap nilai `t` hasil smoothing. Piksel yang tidak pernah escape berwarna hitam. Palet yang sama dipakai oleh versi serial.
- Koordinat imajiner piksel dihitung dengan `ci = cI + vH/2 - ((y + 0.5) / h) * vH` dengan `vH = vW * h / w`, baik pada versi serial maupun Open MPI. Rumus ini mengikuti koreksi asisten pada dokumen QnA, bukan rumus pada spesifikasi bagian 2.2. Pada QnA nomor 9 asisten membenarkan adanya typo di `serial.cpp` sekaligus di spesifikasi ("Untuk ubah silahkan diubah saja"), dan pada nomor 11 asisten menjawab "Ikutin koreksi Akmal ya" untuk rumus tersebut.
- Sebagai konsekuensi, gambar contoh pada `test_cases/examples/` yang dibangkitkan sebelum koreksi tersebut memiliki bentuk yang berbeda dengan keluaran program saat ini. Acuan kebenaran yang dipakai pada laporan ini adalah kesesuaian keluaran Open MPI terhadap keluaran serial (bagian 4.1), sesuai komponen penilaian pada spesifikasi bagian VIII.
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
mpirun --oversubscribe -n 4 ./src/open-mpi/mpi <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Jalankan versi Open MPI dengan hostfile (`hostfile` berisi host yang dapat diakses oleh Open MPI):

```bash
mpirun --hostfile hostfile ./src/open-mpi/mpi <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

### Cluster Open MPI dengan Docker Compose
Folder `src/open-mpi/docker/` berisi `Dockerfile`, `docker-compose.yml`, dan skrip `cluster.sh` untuk membuat cluster lokal berisi 1 sampai 8 container (node). Setiap node menjalankan `sshd`, memiliki batas CPU sendiri, dan memasang repository di `/work`, sehingga path binary sama di semua node. Prasyarat: Docker dengan Docker Compose.

Jalankan dari folder `src/open-mpi/docker/`:

```bash
bash cluster.sh up <nodes> [cpus]      # membangun image, menyalakan node, menulis hostfile
bash cluster.sh compile                # kompilasi serial dan mpi di dalam cluster
bash cluster.sh run <np> <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
bash cluster.sh shell                  # shell di node1
bash cluster.sh down                   # menghentikan dan menghapus container
```

Contoh cluster 4 node dengan 2 CPU per node, lalu 8 proses pada test case 1 (path relatif terhadap root repository):

```bash
bash cluster.sh up 4 2
bash cluster.sh compile
bash cluster.sh run 8 1024 1024 1000 -0.75 0.1 0.1 src/open-mpi/output/v1_sprint.jpg > v1_sprint.txt
```

`hostfile` dibuat otomatis dengan `slots` sama dengan jumlah CPU per node, sehingga `mpirun` menolak jumlah proses yang melebihi total CPU cluster.
