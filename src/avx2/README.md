# Parallelization Report — Mandelbrot Set Plotting with AVX2

## Team Information

- **Team ID:** PanitiaLapanganZonaK1
- **Class:** K01

| Name | Student ID |
|---|---|
| Arghawisesa Dwinanda A | 13524100 |
| Samuelson Dharmawan T | 13524001 |
| Neswa Eka Anggara | 13524136 |
| Nicholas Wise Saragih S | 13524037 |

## 1. Introduction

Implementasi ini memparalelkan perhitungan Mandelbrot menggunakan SIMD AVX2.
Satu proses dengan satu thread komputasi menghitung empat piksel bersebelahan
secara serentak di register 256-bit. Program menghasilkan gambar dari parameter
viewport, kemudian menulis JPG dengan OpenCV. Tidak ada gambar input.

Baseline adalah `src/serial/serial.cpp` di repositori ini. Presisi `double`,
rumus koordinat, pemeriksaan cardioid/bulb, smoothing, dan palet Ember
dipertahankan agar hasil dapat dibandingkan langsung.

## 2. Theory: Parallelizable Operations

Piksel yang berbeda tidak saling bergantung, tetapi iterasi pada satu piksel
bergantung pada nilai kompleks sebelumnya. Karena itu SIMD membagi **piksel**
ke empat lane `double`, bukan membagi urutan iterasi satu piksel.

Operasi koordinat, cardioid/bulb, perkalian, penjumlahan, dan perbandingan
magnitudo memakai intrinsics. Setiap lane dapat selesai pada iterasi berbeda.
Mask aktif mencegah lane yang selesai ikut memengaruhi hasil berikutnya.
Smoothing, interpolasi palet, penyimpanan BGR, dan `cv::imwrite` tetap scalar.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

1. Alokasikan buffer gambar yang awalnya hitam. Persiapkan konstanta vektor.
2. Untuk setiap baris, hitung koordinat imajiner sekali. Proses kolom dalam
   batch empat piksel; perhitungan `cr` mempertahankan urutan pembagian lalu
   perkalian dari baseline.
3. Evaluasi cardioid dan bulb per lane. Jika semua lane interior, langsung
   lanjutkan ke batch berikutnya karena warna hitam sudah ada di buffer.
4. Simpan empat counter 64-bit dalam `__m256i`, mula-mula bernilai `k`.
   Semua lane yang masih aktif mempunyai indeks iterasi yang sama.
5. Pada awal setiap iterasi, bandingkan `zr²+zi² <= 4`. Saat mask berubah,
   simpan `zr`, `zi`, dan indeks iterasi untuk lane yang baru escape.
   `_mm256_blendv_epi8` memilih counter lane tersebut menggunakan instruksi
   integer AVX2. Counter tidak perlu diperbarui pada setiap iterasi.
6. Nonaktifkan lane yang escape, lalu nolkan keadaan dan koordinat kerjanya
   agar lane itu tidak menghasilkan overflow/NaN selama menunggu lane lain.
   Hentikan batch jika tidak ada lane aktif atau batas `k` tercapai.
7. Ekstrak nilai akhir ke array `alignas(32)`, panggil `_mm256_zeroupper()`,
   lalu lakukan smoothing/palet scalar.
   Lane yang mencapai batas atau berada di interior tetap memiliki `n=k` dan hitam.
8. Sisa 1–3 piksel di akhir baris dihitung dengan loop scalar. Lebar kurang dari
   empat ditangani sepenuhnya oleh loop ini.

Operasi floating-point `_mm256_*_pd` berasal dari AVX; pemilihan counter integer
256-bit menggunakan AVX2. Build memakai `-mavx2`. Tidak ada assembly buatan tangan,
flag optimasi compiler, FMA, OpenMP, atau MPI dalam renderer ini.

### 3.2 Code Modifications

Inti loop serial:

```cpp
while (zr * zr + zi * zi <= 4.0 && n < k) {
    double temp = zr * zr - zi * zi + cr;
    zi = 2.0 * zr * zi + ci;
    zr = temp;
    ++n;
}
```

Bagian rekursi vektor (mask dan pencatatan escape dikerjakan sebelum blok ini):

```cpp
const __m256d nextR = _mm256_add_pd(_mm256_sub_pd(zr2, zi2), activeCr);
zi = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(two, zr), zi), activeCi);
zr = nextR;
zr2 = _mm256_mul_pd(zr, zr);
zi2 = _mm256_mul_pd(zi, zi);
```

Urutan `(2*zr)*zi+ci` dipertahankan. Nilai kuadrat disimpan untuk iterasi
berikutnya. Hasil escape disimpan terpisah dari keadaan kerja sehingga tidak
berubah saat lane lain masih dihitung. Pewarnaan memakai fungsi `colorPixel`
yang juga dipakai oleh loop sisa piksel.

CLI memeriksa format angka, nilai finite, batas parameter, dan kapasitas ukuran
buffer. Offset piksel memakai `size_t`. Gagal alokasi atau gagal menulis gambar
menghasilkan exit code bukan nol tanpa ringkasan sukses.

Timing internal mengikuti baseline: `Processing` mencakup seluruh pemanggilan
`mandelbrot`, termasuk alokasi, konstanta/batch, iterasi, ekstraksi lane, dan
pewarnaan. `Output` hanya mencakup `saveJPG`. Keduanya dicetak dalam milidetik.

## 4. Results and Evaluation

Pengujian dijalankan pada 5 Oktober 2026. Parameter resmi diambil langsung dari
[`test_cases/TESTCASE.MD`](../../test_cases/TESTCASE.MD), tanpa mengurangi
resolusi atau jumlah iterasi. Tabel berikut merangkum hasil pengukuran;
contoh keluaran serial dan AVX2 disertakan sebagai gambar dalam laporan.

### 4.1 Correctness

Serial dan AVX2 masing-masing dijalankan tiga kali per kasus. Setiap pasangan
JPG didekode dengan OpenCV dan dibandingkan menggunakan
`src/open-mpi/compare_images.cpp`: ukuran dan tipe harus sama, lalu
`cv::norm(expected, actual, cv::NORM_INF)` harus bernilai nol. Seluruh 21
pasangan menghasilkan nilai piksel hasil dekode yang identik.

| Test case | Pengukuran 1 | Pengukuran 2 | Pengukuran 3 |
|-----------|--------------|--------------|--------------|
| `v1_sprint` | identik | identik | identik |
| `v2_resolution` | identik | identik | identik |
| `v3_abyss` | identik | identik | identik |
| `v4_chaos` | identik | identik | identik |
| `v5_needle` | identik | identik | identik |
| `v6_denormal` | identik | identik | identik |
| `v7_universal` | identik | identik | identik |

Contoh keluaran `v1_sprint` dari pengukuran ketiga:

| Serial Output | AVX2 Output |
|---------------|-------------|
| ![Serial v1_sprint](output/images/v1_sprint_serial.jpg) | ![AVX2 v1_sprint](output/images/v1_sprint_avx2.jpg) |

Pengujian tambahan juga lulus pada 15 pasangan gambar kecil/sprint dan 15 kasus
input/output yang harus ditolak. Lebar 1 sampai 7 menguji loop scalar, batch
empat lane, dan sisa 1 sampai 3 piksel. Kasus lain mencakup viewport campuran,
interior, exterior, deep zoom, serta batas iterasi 1 dan 2. Tes gagal hanya
lulus bila exit code bukan nol, pesan error sesuai, dan tidak ada ringkasan
sukses. Input yang diperiksa meliputi angka salah format atau bersufiks,
`nan`/`inf`, dimensi atau iterasi tidak positif, center atau viewport di luar
batas, argumen tidak lengkap, dan direktori output yang tidak ada.

Pembandingan ini memeriksa JPG hasil dekode. Buffer sebelum encoding dan
counter iterasi tidak dibandingkan secara langsung, sehingga kesamaan JPG
tidak membuktikan bahwa seluruh nilai antara juga identik.

### 4.2 Performance Comparison

Kedua program dijalankan pada perangkat fisik yang sama. Untuk setiap kasus,
urutannya adalah serial lalu AVX2, diulang tiga kali tanpa menjalankan renderer
secara bersamaan. Waktu diambil dari laporan internal program, bukan dari
shell `time`. Tidak ada pengukuran pemanasan khusus; tes regresi dijalankan
sebelum benchmark. CPU affinity dan frekuensi CPU tidak dikunci.

| Spesifikasi | Nilai |
|-------------|-------|
| CPU | Intel Core i7-13620H, 10 core, 16 logical CPU, mendukung AVX2 |
| RAM | 31 GiB menurut `free -h` |
| Sistem operasi | Linux x86_64, kernel `7.2.8-2-cachyos` |
| Compiler dan versi | g++ (GCC) 16.2.1 20260810 |
| Versi OpenCV | 5.0.0 (`opencv5` dari `pkg-config`) |
| Perintah build | `make -B build avx2 src/open-mpi/compare_images` |
| Flag serial | `-std=c++17 -Wall -Wextra -Wpedantic` |
| Flag AVX2 | Flag serial ditambah `-mavx2` |
| Jumlah pengukuran per program per kasus | 3 |
| Statistik yang digunakan | Median `Processing` dan median `Output` secara terpisah |

Makefile memilih OpenCV 5 karena paket `opencv4` tidak tersedia pada mesin ini.
Tidak digunakan `-O1`, `-O2`, `-O3`, atau flag optimasi lain. Perintah kompilasi
yang setara dengan target Makefile pada mesin pengujian:

```bash
g++ -std=c++17 -Wall -Wextra -Wpedantic src/serial/serial.cpp $(pkg-config --cflags --libs opencv5) -o src/serial/serial
g++ -std=c++17 -Wall -Wextra -Wpedantic -mavx2 src/avx2/avx2.cpp $(pkg-config --cflags --libs opencv5) -o src/avx2/avx2
```

Build serial mengeluarkan dua warning komentar dari header OpenCV 5
`photo/ccm.hpp`; kompilasi ketiga executable tetap berhasil.

Tabel berikut memakai milidetik. Kolom `Total` adalah jumlah median
`Processing` dan median `Output`, bukan median durasi total tiap pengukuran.
Median berasal dari tiga sampel untuk setiap versi dan setiap kasus, sehingga
terdapat 42 pengukuran program secara keseluruhan.

#### Serial Version

| Test case | Processing (ms) | Output (ms) | Total (ms) |
|-----------|----------------:|------------:|-----------:|
| `v1_sprint` | 310 | 2 | 312 |
| `v2_resolution` | 7061 | 96 | 7157 |
| `v3_abyss` | 116 | 6 | 122 |
| `v4_chaos` | 24499 | 7 | 24506 |
| `v5_needle` | 2917 | 22 | 2939 |
| `v6_denormal` | 23350 | 8 | 23358 |
| `v7_universal` | 24650 | 99 | 24749 |

#### Parallel Version (AVX2)

Implementasi menggunakan satu thread komputasi dengan empat lane `double`.

| Test case | SIMD lanes | Processing (ms) | Output (ms) | Total (ms) |
|-----------|-----------:|----------------:|------------:|-----------:|
| `v1_sprint` | 4 | 274 | 2 | 276 |
| `v2_resolution` | 4 | 6640 | 97 | 6737 |
| `v3_abyss` | 4 | 33 | 6 | 39 |
| `v4_chaos` | 4 | 16482 | 7 | 16489 |
| `v5_needle` | 4 | 2435 | 23 | 2458 |
| `v6_denormal` | 4 | 15721 | 8 | 15729 |
| `v7_universal` | 4 | 18618 | 95 | 18713 |

### 4.3 Speedup and Efficiency

`Speedup = Processing serial / Processing AVX2`.
Waktu penyimpanan gambar tidak dimasukkan. Empat lane adalah kapasitas SIMD
dalam satu thread; rumus efisiensi MPI/OpenMP berdasarkan jumlah proses atau
thread tidak digunakan di sini. Angka berikut adalah rasio median `Processing`,
dibulatkan menjadi dua angka desimal.

| Test case | Serial Processing (ms) | AVX2 Processing (ms) | Speedup |
|-----------|-----------------------:|---------------------:|--------:|
| `v1_sprint` | 310 | 274 | 1.13x |
| `v2_resolution` | 7061 | 6640 | 1.06x |
| `v3_abyss` | 116 | 33 | 3.52x |
| `v4_chaos` | 24499 | 16482 | 1.49x |
| `v5_needle` | 2917 | 2435 | 1.20x |
| `v6_denormal` | 23350 | 15721 | 1.49x |
| `v7_universal` | 24650 | 18618 | 1.32x |

## 5. Discussion

Median `Processing` AVX2 lebih kecil pada seluruh tujuh kasus. Percepatan
terkecil ada pada `v2_resolution`, dari 7061 ms menjadi 6640 ms (1.06x).
Viewport kasus ini berada jauh di sebelah kanan himpunan Mandelbrot, sehingga
piksel cepat escape. Penyiapan batch, mask, ekstraksi lane, dan pewarnaan
scalar menjadi bagian besar dari pekerjaan. Percobaan ini tidak memisahkan
waktu tiap tahap, jadi kontribusi masing-masing overhead belum diukur.

Pada `v4_chaos` dan `v6_denormal`, waktu turun dari 24499 ms menjadi 16482 ms
dan dari 23350 ms menjadi 15721 ms. Keduanya memberi speedup sekitar 1.49x.
Iterasi yang lebih panjang memberi lebih banyak pekerjaan untuk loop vektor,
tetapi empat lane tetap tidak menghasilkan percepatan empat kali. Lane yang
selesai lebih awal harus menunggu lane paling lama dalam batch, sementara
smoothing dan palet tetap scalar. Build tanpa optimasi juga mempertahankan
biaya penyimpanan temporer pada operasi intrinsics.

`v3_abyss` memberi speedup tertinggi, 3.52x, dengan waktu 116 ms menjadi 33 ms.
Seluruh viewport kasus ini berada di main cardioid dan menghasilkan gambar
hitam. AVX2 dapat melewati satu batch interior tanpa iterasi atau pewarnaan
tambahan karena buffer sudah hitam. Angka tersebut mengukur jalur pemeriksaan
interior, sehingga tidak mewakili percepatan escape-time pada deep zoom.

Implementasi mengurangi overhead dengan memindahkan pencatatan hasil dan counter
ke kejadian escape saja, menyimpan kuadrat untuk iterasi berikutnya, menghitung
`ci` sekali per baris, menyimpan `log(1+k)` sekali per render, serta langsung
melewati batch yang seluruhnya interior.
Sebelum memanggil fungsi matematika scalar, `_mm256_zeroupper()` membersihkan
bagian atas register YMM untuk menghindari penalti transisi ke legacy SSE dalam
pustaka. Intrinsic ini juga dipanggil sebelum loop sisa dan sebelum return.
Ini mengikuti [panduan Intel tentang transisi AVX/SSE](https://www.intel.com/content/dam/develop/external/us/en/documents/11mc12-avoiding-2bavx-sse-2btransition-2bpenalties-2brh-2bfinal-809104.pdf).

Waktu penulisan JPG tidak ikut dihitung dalam speedup. Median `Output` pada
kasus 8192x8192 berkisar 95 sampai 99 ms, sedangkan pada deep zoom 2160x2160
hanya 7 sampai 8 ms. Tiga pengukuran membantu mengurangi pengaruh satu sampel
yang menyimpang, tetapi belum cukup untuk menyatakan hasil berlaku pada mesin
atau kondisi sistem lain. Urutan selalu serial lalu AVX2 dan scheduler bebas
memilih core; pengaruh urutan, cache, dan frekuensi CPU belum diuji terpisah.

## 6. Conclusion

Implementasi memproses empat piksel per batch dengan presisi `double`, mask
aktif, dan pencatatan hasil escape per lane. Seluruh 21 pasangan JPG dari
tujuh kasus resmi identik setelah dekode, dan tes regresi mencakup lebar yang
tidak habis dibagi empat serta kegagalan input/output.

Pada Intel Core i7-13620H yang digunakan, speedup median `Processing` berkisar
1.06x sampai 3.52x. Dua kasus deep zoom mencatat sekitar 1.49x, sedangkan
nilai tertinggi berasal dari kasus interior yang melewati iterasi utama.
Hasil ini mendukung penggunaan SIMD untuk implementasi ini, dengan batasan
bahwa pewarnaan dan penulisan JPG masih scalar.

## 7. Additional Notes

- Palet kelompok Ember sama dengan serial: `(5,5,30)`, `(120,20,110)`,
  `(230,80,40)`, `(255,200,60)`, `(255,255,220)` dengan interpolasi linear.
- Koordinat imajiner memakai `cI + vH/2 - ((y + 0.5)/h)*vH`, sesuai baseline
  repositori. Laporan milestone sebelumnya menyebut koreksi asisten di QnA;
  dokumen QnA sendiri tidak disertakan pada tinjauan ini. Gambar contoh lama
  bukan acuan pembandingan; acuan adalah hasil serial saat ini.
- Double dipertahankan untuk viewport deep zoom. Smoothing menggunakan
  `pow(log(1+s)/log(1+k), 0.5)` seperti baseline, tanpa pendekatan logaritma.
- Binary memerlukan CPU dan OS yang mendukung AVX2; tidak ada runtime dispatch
  ke renderer scalar pada mesin tanpa AVX2.

## 8. References

1. *IF3130 - Tugas Kecil Sistem Paralel dan Terdistribusi 2026*, bagian III, VI,
   VIII, IX, dan X.
2. [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html),
   tipe register, operasi AVX floating-point, dan AVX2 integer.
3. `src/serial/serial.cpp`, baseline numerik dan palet.
4. `src/open_mp/mp.cpp` dan `src/open_mp/test_openmp.sh`, pola CLI dan pengujian.
5. `src/open-mpi/compare_images.cpp`, pembanding piksel hasil dekode OpenCV.

## 9. How to Run

Prasyarat: CPU x86 dengan AVX2, compiler C++17, GNU Make, `pkg-config`, dan OpenCV.
`clang-format` diperlukan untuk pemeriksaan format. Makefile mendeteksi OpenCV 4 atau 5; versi dapat dipilih
melalui `OPENCV_PKG=opencv4` atau `OPENCV_PKG=opencv5`.

Dari root repositori:

```bash
make build avx2
./src/avx2/avx2 <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Contoh menjalankan dan membandingkan `v1_sprint` tanpa skrip tambahan:

```bash
make build avx2 src/open-mpi/compare_images
./src/serial/serial 1024 1024 1000 -0.75 0.1 0.1 serial.jpg > serial.txt
./src/avx2/avx2 1024 1024 1000 -0.75 0.1 0.1 avx2.jpg > avx2.txt
./src/open-mpi/compare_images serial.jpg avx2.jpg
```

Exit code nol tanpa pesan dari pembanding berarti gambar hasil dekode identik.
Gunakan parameter resmi yang sama untuk kedua program pada setiap kasus.
Untuk mengulang pengukuran, jalankan serial lalu AVX2 tiga kali per kasus,
simpan setiap stdout dengan nama berbeda, dan ambil median `Processing` serta
`Output` secara terpisah. Bandingkan gambar pada setiap pasangan pengukuran;
speedup memakai rasio median `Processing`.

Build langsung sesuai spesifikasi juga didukung:

```bash
cd src/avx2
g++ -mavx2 avx2.cpp -o avx2 $(pkg-config --cflags --libs opencv4)
./avx2 <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

Ganti setiap placeholder dengan nilai parameter dan nama file yang diinginkan:

| Argumen | Arti |
|---|---|
| `<w>` | Lebar gambar |
| `<h>` | Tinggi gambar |
| `<k>` | Jumlah iterasi maksimum |
| `<cR>` | Koordinat pusat riil |
| `<cI>` | Koordinat pusat imajiner |
| `<vW>` | Lebar viewport |
| `<output.jpg>` | Nama file gambar keluaran |
| `<output.txt>` | Nama file laporan keluaran |

## 10. Pengumpulan dan demo

Pengumpulan milestone 3 memakai source dan laporan pada `src/avx2/`, dengan
tag `tucil-3` pada commit final sebelum 5 Oktober 2026 pukul 23.30 WIB.
Status implementasi dan hasil pengujian tidak berarti tag sudah dibuat.

Untuk demo, tampilkan `git status` dan `git log`, lakukan kompilasi, lalu
jalankan dua kasus resmi yang sama pada serial dan AVX2 secara lokal.
Tampilkan gambar, hasil pembandingan, waktu `Processing`, serta beberapa
nilai elemen matriks/piksel yang sama pada kedua gambar (misalnya BGR pada
sudut, pusat, dan tepi setelah dekode). Jelaskan pembagian empat lane, mask
aktif, dan penanganan sisa piksel. Jika video memotong bagian menunggu
eksekusi, timestamp mulai dan selesai harus tetap terlihat. Video seluruh
tugas maksimal 20 menit dan dikumpulkan paling lambat 18 Oktober 2026
pukul 19.30 WIB sesuai spesifikasi.
