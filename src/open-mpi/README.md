# Parallelization Report — Mandelbrot Set Plotting with Open MPI

## Team Information
- **Team ID:** PanitiaLapanganZonaK1
- **Class:**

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
   - [Correctness](#41-correctness)
   - [Performance Comparison](#42-performance-comparison)
   - [Speedup and Efficiency](#43-speedup-and-efficiency)
5. [Discussion](#5-discussion)
6. [Conclusion](#6-conclusion)
7. [Additional Notes (Optional)](#7-additional-notes-optional)
8. [References](#8-references)
9. [How to Run](#9-how-to-run)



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

| Serial Output | Parallel Output |
|---------------|-----------------|
|               |                 |



### 4.2 Performance Comparison

#### Serial Version
| Parameters (w×h, k) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----------------------|-----------------------|-------------------|------------------|
|                      |                       |                   |                  |
|                      |                       |                   |                  |
|                      |                       |                   |                  |

#### Parallel Version (Open MPI)
| Parameters (w×h, k) | Number of Processes | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----------------------|----------------------|-----------------------|-------------------|------------------|
|                      | 2                    |                       |                   |                  |
|                      | 4                    |                       |                   |                  |
|                      | 8                    |                       |                   |                  |



### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time
- **Efficiency** = Speedup / Number of Processes



## 5. Discussion



## 6. Conclusion



## 7. Additional Notes (Optional)
- Pewarnaan memakai palet kelompok bernama "Ember": lima titik warna RGB berjarak sama, `(5,5,30)`, `(120,20,110)`, `(230,80,40)`, `(255,200,60)`, dan `(255,255,220)`, dengan interpolasi linear terhadap nilai `t` hasil smoothing. Piksel yang tidak pernah escape berwarna hitam. Palet yang sama dipakai oleh versi serial.
- Koordinat imajiner piksel dihitung dengan `ci = cI - vH/2 + ((y + 0.5) / h) * vH` dengan `vH = vW * h / w`, baik pada versi serial maupun Open MPI.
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
