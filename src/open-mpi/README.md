# Laporan Milestone Open MPI: Mandelbrot

## Identitas tim

- **Team ID:** `PanitiaLapanganZonaK1`
- **Mata kuliah:** `IF3130 — Sistem Paralel dan Terdistribusi`

| Nama | NIM |
|---|---:|
| Arghawisesa Dwinanda A | 13524100 |
| Samuelson Dharmawan T | 13524001 |
| Neswa Eka Anggara | 13524136 |
| Nicholas Wise Saragih S | 13524037 |

## Tujuan dan algoritma

Program ini merender himpunan Mandelbrot menjadi JPG. Setiap piksel memetakan
koordinatnya ke bidang kompleks, menjalankan iterasi escape-time
`z_(n+1) = z_n^2 + c` sampai escape atau mencapai `k`, lalu mengubah jumlah
iterasi menjadi warna. Cardioid dan period-2 bulb check dilewati langsung
sebagai bagian dari perhitungan piksel.

Piksel tidak saling bergantung, sehingga pekerjaan utama dapat dibagi per baris.
Program tidak membaca gambar masukan. Beban yang diparalelkan adalah perhitungan
nilai piksel, sedangkan encoding JPG tetap dilakukan oleh rank 0.

## Desain MPI

Tinggi gambar `h` dibagi menjadi rentang baris kontigu. Untuk rank `rank` dari
`size` proses, batasnya adalah:

```text
start = h * rank / size
end   = h * (rank + 1) / size
```

Dengan rumus ini, sisa baris terbagi tanpa asumsi bahwa `h` habis dibagi `size`,
termasuk saat jumlah proses lebih besar daripada jumlah baris. Setiap proses:

1. Menghitung hanya baris `[start, end)`.
2. Menyimpan hasil dalam buffer lokal BGR berukuran `(end - start) * w * 3`.
3. Mengukur waktu komputasi lokal.

Waktu `Processing` yang dilaporkan rank 0 adalah nilai maksimum waktu komputasi
lokal melalui `MPI_Reduce(..., MPI_MAX, ...)`. Setelah itu, seluruh buffer lokal
dikumpulkan ke image penuh dengan `MPI_Gatherv`, memakai `recvcounts` dan
`displs` agar partisi tidak merata tetap benar. Hanya rank 0 yang membuat
`cv::Mat` dari buffer tersebut dan menulis JPG, sehingga `Output` adalah waktu
encoding JPG oleh rank 0.

Implementasi menggunakan message passing Open MPI dan tidak memakai threading.

## Validasi correctness

`src/open-mpi/test_mpi.sh` membandingkan gambar serial dan MPI setelah keduanya
didekode menggunakan OpenCV. Comparator memeriksa ukuran, tipe, dan kesamaan
setiap nilai piksel dengan norma infinity.

Hasil pengujian yang terverifikasi:

- Kasus `17x5`, `k=64`, `cR=-0.75`, `cI=0.1`, `vW=0.1`, dengan 1, 2, dan 4 proses.
- Kasus `11x3`, `k=64`, `cR=-0.75`, `cI=0.1`, `vW=0.1`, dengan 1, 2, dan 4 proses.

Semua perbandingan decoded-pixel tersebut berhasil. Kedua kasus sengaja
mencakup tinggi gambar yang tidak habis dibagi jumlah proses.

## Benchmark lokal

Tabel berikut adalah **satu pengukuran lokal pada satu host**, bukan hasil
multi-VM. Parameter yang dipakai adalah `1024x1024`, `k=1000`,
`cR=-0.75`, `cI=0.1`, dan `vW=0.1`.

| Konfigurasi | Proses | Processing | Output |
|---|---:|---:|---:|
| Serial | 1 | 570 ms | 2 ms |
| Open MPI | 4 | 195 ms | 2 ms |

`Processing` serial dibandingkan dengan waktu maksimum komputasi lokal MPI.
`Output` tidak menunjukkan percepatan pada pengukuran ini karena tetap berupa
encoding JPG rank 0.

### Speedup dan efisiensi

Dengan waktu komputasi di atas:

```text
speedup    = 570 / 195 = 2.92×
efficiency = 2.92 / 4 = 0.729 = 72.9%
```

Angka ini hanya mewakili pengukuran lokal tersebut. Dokumen ini tidak
mengekstrapolasikannya menjadi hasil multi-VM atau konfigurasi lain.

## Perintah build, run, dan test

Secara default Makefile memakai paket OpenCV yang disetel oleh `OPENCV_PKG`
dan nilainya adalah `opencv5`. Jika mesin menyediakan OpenCV 4, tambahkan
`OPENCV_PKG=opencv4` pada perintah yang relevan.

Build MPI:

```bash
make mpi
```

Build dengan OpenCV 4:

```bash
make OPENCV_PKG=opencv4 mpi
```

Jalankan seluruh correctness test:

```bash
make test-mpi
```

Perintah serial:

```bash
./serial/serial <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Contoh menjalankan MPI pada satu host dengan empat proses:

```bash
mpirun --oversubscribe -n 4 ./src/open-mpi/mpi \
  1024 1024 1000 -0.75 0.1 0.1 output-mpi.jpg > output-mpi.txt
```

Contoh menjalankan MPI dengan hostfile pada lingkungan yang menyediakan
beberapa host:

```bash
mpirun --hostfile hostfile -n 4 ./src/open-mpi/mpi \
  1024 1024 1000 -0.75 0.1 0.1 output-mpi.jpg > output-mpi.txt
```

`hostfile` harus berisi host yang memang dapat diakses oleh Open MPI. Jumlah
proses dan pemetaan host ditentukan oleh perintah `mpirun` serta isi hostfile.

## Limitasi

- Benchmark yang tersedia di laporan ini hanya satu pengukuran pada satu host.
- Encoding JPG tidak diparalelkan dan hanya dilakukan oleh rank 0.
- Komunikasi `MPI_Gatherv` dan sinkronisasi dapat menjadi overhead, terutama
  untuk gambar kecil atau jumlah proses yang besar.
- Program membutuhkan compiler C++17, Open MPI, `pkg-config`, dan OpenCV dengan
  modul core serta imgcodecs.
- Implementasi ini hanya menggunakan proses Open MPI dan tidak menambahkan model
  eksekusi lain.

## Referensi

1. `src/open-mpi/mpi.cpp`, implementasi pembagian baris, perhitungan Mandelbrot,
   timing, `MPI_Reduce`, `MPI_Gatherv`, dan penulisan JPG.
2. `src/open-mpi/test_mpi.sh` dan `src/open-mpi/compare_images.cpp`, prosedur pengujian
   serta pembandingan piksel hasil dekode.
3. `spek.md`, spesifikasi tugas dan definisi pengukuran `Processing` serta
   `Output`.
4. Open MPI Documentation, https://docs.open-mpi.org/
5. OpenCV Documentation, https://docs.opencv.org/
