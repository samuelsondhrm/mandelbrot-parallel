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

Pengujian dan pengukuran performa akan dilakukan oleh anggota kelompok.
Bagian ini perlu dilengkapi dengan hasil pengujian sebelum pengumpulan akhir.

### 4.1 Correctness

Bandingkan keluaran AVX2 dengan baseline serial untuk parameter yang sama dari
[`test_cases/TESTCASE.MD`](../../test_cases/TESTCASE.MD). Lengkapi hasil perbandingan
untuk ketujuh kasus resmi, termasuk contoh gambar serial dan AVX2.

Isi kolom hasil dengan `identik` atau penjelasan perbedaan yang ditemukan.

| Test case | Serial vs AVX2 |
|-----------|----------------|
| `v1_sprint` | — |
| `v2_resolution` | — |
| `v3_abyss` | — |
| `v4_chaos` | — |
| `v5_needle` | — |
| `v6_denormal` | — |
| `v7_universal` | — |

| Serial Output | AVX2 Output |
|---------------|-------------|
| Tambahkan gambar keluaran serial | Tambahkan gambar keluaran AVX2 untuk kasus yang sama |

### 4.2 Performance Comparison

Lengkapi spesifikasi perangkat, perintah kompilasi, dan tabel waktu `Processing`
serta `Output` untuk serial dan AVX2. Kedua program harus dijalankan pada
perangkat fisik yang sama tanpa flag optimasi compiler.

| Spesifikasi | Nilai |
|-------------|-------|
| CPU | — |
| RAM | — |
| Sistem operasi | — |
| Compiler dan versi | — |
| Versi OpenCV | — |
| Perintah kompilasi serial | — |
| Perintah kompilasi AVX2 | — |
| Jumlah pengukuran per program per kasus | — |
| Statistik yang digunakan (satu pengukuran/rerata/median) | — |

Isi waktu dalam milidetik dari ringkasan program. `Total = Processing + Output`.
Gunakan metode pengukuran yang sama untuk serial dan AVX2.

#### Serial Version

| Test case | Processing (ms) | Output (ms) | Total (ms) |
|-----------|----------------:|------------:|-----------:|
| `v1_sprint` | — | — | — |
| `v2_resolution` | — | — | — |
| `v3_abyss` | — | — | — |
| `v4_chaos` | — | — | — |
| `v5_needle` | — | — | — |
| `v6_denormal` | — | — | — |
| `v7_universal` | — | — | — |

#### Parallel Version (AVX2)

Implementasi menggunakan satu thread komputasi dengan empat lane `double`.

| Test case | SIMD lanes | Processing (ms) | Output (ms) | Total (ms) |
|-----------|-----------:|----------------:|------------:|-----------:|
| `v1_sprint` | 4 | — | — | — |
| `v2_resolution` | 4 | — | — | — |
| `v3_abyss` | 4 | — | — | — |
| `v4_chaos` | 4 | — | — | — |
| `v5_needle` | 4 | — | — | — |
| `v6_denormal` | 4 | — | — | — |
| `v7_universal` | 4 | — | — | — |

### 4.3 Speedup and Efficiency

`Speedup = Processing serial / Processing AVX2`.
Waktu penyimpanan gambar tidak dimasukkan. Empat lane adalah kapasitas SIMD
dalam satu thread; rumus efisiensi MPI/OpenMP berdasarkan jumlah proses atau
thread tidak digunakan di sini. Lengkapi angka speedup dari hasil pengukuran.

| Test case | Serial Processing (ms) | AVX2 Processing (ms) | Speedup |
|-----------|-----------------------:|---------------------:|--------:|
| `v1_sprint` | — | — | — |
| `v2_resolution` | — | — | — |
| `v3_abyss` | — | — | — |
| `v4_chaos` | — | — | — |
| `v5_needle` | — | — | — |
| `v6_denormal` | — | — | — |
| `v7_universal` | — | — | — |

## 5. Discussion

Mask dan ekstraksi lane menambah pekerjaan yang tidak ada pada loop scalar.
Tanpa optimasi compiler, biaya intrinsics dan penyimpanan temporer juga tetap
terlihat. Penggunaan empat lane tidak menjamin percepatan empat kali.

Implementasi mengurangi overhead dengan memindahkan pencatatan hasil dan counter
ke kejadian escape saja, menyimpan kuadrat untuk iterasi berikutnya, menghitung
`ci` sekali per baris, menyimpan `log(1+k)` sekali per render, serta langsung
melewati batch yang seluruhnya interior.
Sebelum memanggil fungsi matematika scalar, `_mm256_zeroupper()` membersihkan
bagian atas register YMM untuk menghindari penalti transisi ke legacy SSE dalam
pustaka. Intrinsic ini juga dipanggil sebelum loop sisa dan sebelum return.
Ini mengikuti [panduan Intel tentang transisi AVX/SSE](https://www.intel.com/content/dam/develop/external/us/en/documents/11mc12-avoiding-2bavx-sse-2btransition-2bpenalties-2brh-2bfinal-809104.pdf).

Lane yang sudah selesai tetap menganggur sampai lane terlama selesai. SIMD paling
menguntungkan ketika empat lane memiliki pekerjaan yang cukup panjang dan mirip.

Smoothing dan palet masih scalar, demikian pula I/O. Analisis hasil pengukuran,
termasuk kasus yang lebih cepat atau lebih lambat dari serial, akan dilengkapi
setelah pengujian kelompok selesai.

## 6. Conclusion

Implementasi memproses empat piksel per batch dengan presisi `double`, mask
aktif, dan pencatatan hasil escape per lane. Kesimpulan mengenai correctness
dan percepatan akan dilengkapi berdasarkan hasil pengujian kelompok.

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
