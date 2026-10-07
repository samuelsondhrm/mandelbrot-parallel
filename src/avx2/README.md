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
256-bit menggunakan AVX2. Build memakai `-O2 -mavx2` (lihat bagian 3.3). Tidak ada
assembly buatan tangan, FMA, OpenMP, atau MPI dalam renderer ini.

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

### 3.3 Flag Kompilasi `-O2`

Revisi spesifikasi Tucil 3 dan jawaban asisten pada QnA #22 memperbolehkan
`-O2` **khusus untuk AVX2**. Baseline serial tetap dikompilasi tanpa flag
optimasi, sesuai FAQ #2 bahwa serial pembanding memakai versi biasa.

Tanpa optimasi (`-O0`), GCC menyimpan setiap variabel di stack agar program
mudah di-debug. Setiap nilai `__m256d` dimuat dan disimpan kembali sebagai
32 byte di sekitar setiap instruksi vektor, dan fungsi tidak di-inline
(QnA #21–#22). Dengan `-O2`, compiler melakukan alokasi register, inlining,
dan penghapusan load/store redundan sehingga `zr`, `zi`, `zr2`, `zi2`, mask,
dan konstanta loop tetap berada di register YMM selama iterasi.

Paralelisasi SIMD tetap ditulis manual dengan intrinsics `_mm256_*`:

- Disassembly `objdump -d src/avx2/avx2` pada fungsi `mandelbrot` berisi
  `vmulpd`, `vaddpd`, `vsubpd`, `vdivpd`, `vcmplepd`, `vmovmskpd`,
  `vblendvpd`, dan `vpblendvb`, sesuai intrinsics di source.
- Tidak ada panggilan pustaka matematika vektor (SVML, SLEEF, atau libmvec;
  lihat QnA #19). `sqrt`, `log`, `log2`, dan `pow` pada pewarnaan tetap
  fungsi scalar dari libm.
- `-mavx2` tidak mengaktifkan FMA, sehingga compiler tidak menggabungkan
  perkalian dan penjumlahan menjadi `vfmadd`. Urutan pembulatan sama dengan
  serial, dan gambar tetap identik.
- Build diagnostik `-O2 -mavx2 -fno-tree-vectorize -fno-tree-slp-vectorize`
  mematikan auto-vectorization GCC. Perbandingannya di bagian 4.4 memisahkan
  efek auto-vectorization dari optimasi umum compiler.

## 4. Results and Evaluation

Pengujian ulang setelah revisi `-O2` dijalankan pada TODO (tanggal benchmark). Parameter resmi
diambil langsung dari [`test_cases/TESTCASE.MD`](../../test_cases/TESTCASE.MD),
tanpa mengurangi resolusi atau jumlah iterasi. Stdout setiap pengukuran
disimpan di [`output/`](output/) (lihat bagian 4.2).

### 4.1 Correctness

Untuk setiap kasus dan setiap pengukuran, serial, AVX2 `-O2`, dan AVX2 `-O0`
dijalankan dengan parameter yang sama. Setiap JPG didekode dengan OpenCV dan
dibandingkan dengan keluaran serial menggunakan
`src/open-mpi/compare_images.cpp`: ukuran dan tipe harus sama, lalu
`cv::norm(expected, actual, cv::NORM_INF)` harus bernilai nol. Ringkasan
pembandingan ada di [`output/correctness.txt`](output/correctness.txt).

> **TODO (Nicholas):** ringkas `output/correctness.txt` (jumlah pasangan
> identik untuk AVX2 `-O2` dan `-O0`, 3 pengukuran × 7 kasus).

Contoh keluaran `v1_sprint`:

| Serial Output | AVX2 Output |
|---------------|-------------|
| ![Serial v1_sprint](output/images/v1_sprint_serial.jpg) | ![AVX2 v1_sprint](output/images/v1_sprint_avx2.jpg) |

Sebelum benchmark, `make test-avx2` (`src/avx2/test_avx2.sh`) dijalankan
sebagai tes regresi. Tes ini membandingkan gambar serial dan AVX2 pada:

- lebar 1 sampai 9, yang mencakup jalur scalar penuh (lebar < 4), batch empat
  lane, dan sisa 1 sampai 3 piksel setelah loop vektor;
- batas iterasi 1 dan 2, tinggi ganjil, viewport interior (semua lane
  dilewati oleh pemeriksaan cardioid), exterior, campuran dengan bulb, deep
  zoom, dan `v1_sprint` ukuran penuh;
- input yang harus ditolak: angka salah format, parameter di luar batas, dan
  direktori output yang tidak ada. Tes ini lulus hanya bila exit code bukan
  nol, pesan error sesuai, dan tidak ada ringkasan sukses.

Pembandingan ini memeriksa JPG hasil dekode. Buffer sebelum encoding dan
counter iterasi tidak dibandingkan secara langsung, sehingga kesamaan JPG
tidak membuktikan bahwa seluruh nilai antara juga identik.

### 4.2 Performance Comparison

Semua program dijalankan pada perangkat fisik yang sama dengan pengukuran
OpenMP, sesuai QnA #24. Untuk setiap kasus, urutannya adalah serial, AVX2
`-O2`, lalu AVX2 `-O0`, diulang tiga kali tanpa menjalankan renderer secara
bersamaan. Waktu diambil dari laporan internal program, bukan dari shell
`time`. Tes regresi dijalankan sebelum benchmark. Tidak ada pengukuran
pemanasan khusus, dan CPU affinity serta frekuensi CPU tidak dikunci.

AVX2 `-O0` adalah source yang sama dikompilasi tanpa `-O2`. Kolom ini
ditampilkan sesuai FAQ #2 agar kontribusi SIMD (serial → AVX2 `-O0`) dan
kontribusi optimasi compiler (AVX2 `-O0` → AVX2 `-O2`) terlihat terpisah.
Binary resmi milestone ini tetap AVX2 `-O2`.

| Spesifikasi | Nilai |
|-------------|-------|
| CPU | Intel Core i7-13620H, 10 core, 16 logical CPU, mendukung AVX2 |
| RAM, OS, compiler, OpenCV | TODO dari `output/environment.txt` |
| Perintah build | `make -B build avx2 src/open-mpi/compare_images` |
| Flag serial | `-std=c++17 -Wall -Wextra -Wpedantic` |
| Flag AVX2 (resmi) | Flag serial ditambah `-O2 -mavx2` |
| Flag AVX2 `-O0` (pembanding) | Flag serial ditambah `-mavx2` |
| Jumlah pengukuran per program per kasus | 3 |
| Statistik yang digunakan | Median `Processing` dan median `Output` secara terpisah |

Perintah kompilasi yang setara dengan target Makefile:

```bash
g++ -std=c++17 -Wall -Wextra -Wpedantic src/serial/serial.cpp $(pkg-config --cflags --libs opencv5) -o src/serial/serial
g++ -std=c++17 -Wall -Wextra -Wpedantic -O2 -mavx2 src/avx2/avx2.cpp $(pkg-config --cflags --libs opencv5) -o src/avx2/avx2
```

Tabel berikut memakai milidetik. Kolom `Total` adalah jumlah median
`Processing` dan median `Output`, bukan median durasi total tiap pengukuran.
Data mentah tersimpan di `output/Serial/`, `output/Parallel/` (AVX2 `-O2`),
dan `output/Diagnostic/` (AVX2 `-O0` dan build tanpa auto-vectorization).

> **TODO (Nicholas):** isi seluruh tabel bagian 4.2–4.4 dari median data di
> `output/` hasil `benchmark_avx2_O2.sh` pada i7-13620H.

#### Serial Version

| Test case | Processing (ms) | Output (ms) | Total (ms) |
|-----------|----------------:|------------:|-----------:|
| `v1_sprint` | TODO | TODO | TODO |
| `v2_resolution` | TODO | TODO | TODO |
| `v3_abyss` | TODO | TODO | TODO |
| `v4_chaos` | TODO | TODO | TODO |
| `v5_needle` | TODO | TODO | TODO |
| `v6_denormal` | TODO | TODO | TODO |
| `v7_universal` | TODO | TODO | TODO |

#### Parallel Version (AVX2 `-O2`, binary resmi)

Implementasi menggunakan satu thread komputasi dengan empat lane `double`.

| Test case | Processing (ms) | Output (ms) | Total (ms) |
|-----------|----------------:|------------:|-----------:|
| `v1_sprint` | TODO | TODO | TODO |
| `v2_resolution` | TODO | TODO | TODO |
| `v3_abyss` | TODO | TODO | TODO |
| `v4_chaos` | TODO | TODO | TODO |
| `v5_needle` | TODO | TODO | TODO |
| `v6_denormal` | TODO | TODO | TODO |
| `v7_universal` | TODO | TODO | TODO |

#### AVX2 `-O0` (pembanding, FAQ #2)

| Test case | Processing (ms) | Output (ms) | Total (ms) |
|-----------|----------------:|------------:|-----------:|
| `v1_sprint` | TODO | TODO | TODO |
| `v2_resolution` | TODO | TODO | TODO |
| `v3_abyss` | TODO | TODO | TODO |
| `v4_chaos` | TODO | TODO | TODO |
| `v5_needle` | TODO | TODO | TODO |
| `v6_denormal` | TODO | TODO | TODO |
| `v7_universal` | TODO | TODO | TODO |

### 4.3 Speedup and Efficiency

`Speedup = Processing serial / Processing AVX2`. Waktu penyimpanan gambar tidak
dimasukkan. Empat lane adalah kapasitas SIMD dalam satu thread; rumus efisiensi
MPI/OpenMP berdasarkan jumlah proses atau thread tidak digunakan di sini. Angka
berikut adalah rasio median `Processing`, dibulatkan menjadi dua angka desimal.

- **Speedup `-O0`** = serial / AVX2 `-O0`: kontribusi SIMD saja.
- **Speedup `-O2`** = serial / AVX2 `-O2`: speedup resmi milestone ini.
- **`-O0` → `-O2`** = AVX2 `-O0` / AVX2 `-O2`: kontribusi optimasi compiler.

| Test case | Serial (ms) | AVX2 `-O0` (ms) | AVX2 `-O2` (ms) | Speedup `-O0` | Speedup `-O2` | `-O0` → `-O2` |
|-----------|------------:|----------------:|----------------:|--------------:|--------------:|--------------:|
| `v1_sprint` | TODO | TODO | TODO | TODO | TODO | TODO |
| `v2_resolution` | TODO | TODO | TODO | TODO | TODO | TODO |
| `v3_abyss` | TODO | TODO | TODO | TODO | TODO | TODO |
| `v4_chaos` | TODO | TODO | TODO | TODO | TODO | TODO |
| `v5_needle` | TODO | TODO | TODO | TODO | TODO | TODO |
| `v6_denormal` | TODO | TODO | TODO | TODO | TODO | TODO |
| `v7_universal` | TODO | TODO | TODO | TODO | TODO | TODO |

> **TODO (Nicholas):** tambahkan rata-rata, minimum, dan maksimum speedup `-O2`.

### 4.4 Diagnostik Auto-Vectorization

Build diagnostik memakai `-O2 -mavx2 -fno-tree-vectorize -fno-tree-slp-vectorize`
(bukan binary resmi), dijalankan pada dua kasus representatif: `v2_resolution`
(piksel cepat escape) dan `v4_chaos` (iterasi panjang).

| Test case | AVX2 `-O2` (ms) | Tanpa auto-vectorization (ms) | Selisih |
|-----------|----------------:|------------------------------:|--------:|
| `v2_resolution` | TODO | TODO | TODO |
| `v4_chaos` | TODO | TODO | TODO |

## 5. Discussion

> **TODO (Nicholas):** tulis berdasarkan angka final. Pertanyaan yang perlu
> dijawab:
>
> 1. Seberapa besar `-O2` meningkatkan performa (kolom `-O0` → `-O2`)?
> 2. Kasus mana yang peningkatannya terbesar, dan kenapa (overhead spill
>    stack pada `-O0` paling terasa pada loop iterasi panjang)?
> 3. Kasus mana yang masih lambat (misalnya `v2_resolution`: piksel cepat
>    escape, sehingga penyiapan batch, mask, dan pewarnaan scalar dominan)?
> 4. Kenapa speedup `-O0` tidak mencapai 4x, dan kenapa speedup `-O2` bisa
>    melebihi 4x (serial tetap `-O0`, sedangkan AVX2 mendapat optimasi
>    compiler)? Apakah bagian 4.4 menunjukkan percepatan berasal dari
>    auto-vectorization atau dari alokasi register?
> 5. `v3_abyss` seluruhnya interior: angkanya mengukur jalur pemeriksaan
>    cardioid, bukan escape-time.

Speedup tidak mencapai empat kali lipat per lane karena beberapa faktor:
lane yang selesai lebih awal harus menunggu lane paling lama dalam batch
(divergence), mask dan pencatatan escape menambah instruksi, smoothing dan
palet tetap scalar, sisa 1–3 piksel per baris dihitung scalar, dan jumlah
iterasi antar-piksel tidak seimbang.

Implementasi mengurangi overhead dengan memindahkan pencatatan hasil dan counter
ke kejadian escape saja, menyimpan kuadrat untuk iterasi berikutnya, menghitung
`ci` sekali per baris, menyimpan `log(1+k)` sekali per render, serta langsung
melewati batch yang seluruhnya interior.
Sebelum memanggil fungsi matematika scalar, `_mm256_zeroupper()` membersihkan
bagian atas register YMM untuk menghindari penalti transisi ke legacy SSE dalam
pustaka. Intrinsic ini juga dipanggil sebelum loop sisa dan sebelum return.
Ini mengikuti [panduan Intel tentang transisi AVX/SSE](https://www.intel.com/content/dam/develop/external/us/en/documents/11mc12-avoiding-2bavx-sse-2btransition-2bpenalties-2brh-2bfinal-809104.pdf).

Waktu penulisan JPG tidak ikut dihitung dalam speedup. Tiga pengukuran membantu
mengurangi pengaruh satu sampel yang menyimpang, tetapi belum cukup untuk
menyatakan hasil berlaku pada mesin atau kondisi sistem lain. Scheduler bebas
memilih core; pengaruh urutan, cache, dan frekuensi CPU belum diuji terpisah.

## 6. Conclusion

Implementasi memproses empat piksel per batch dengan presisi `double`, mask
aktif, dan pencatatan hasil escape per lane. Keluaran AVX2 identik dengan
serial setelah dekode, dan tes regresi mencakup lebar yang tidak habis dibagi
empat serta kegagalan input/output.

> **TODO (Nicholas):** rentang speedup `-O2` dan `-O0` pada i7-13620H, serta
> kesimpulan kontribusi SIMD vs optimasi compiler.

## 7. Additional Notes

- Palet kelompok Ember sama dengan serial: `(5,5,30)`, `(120,20,110)`,
  `(230,80,40)`, `(255,200,60)`, `(255,255,220)` dengan interpolasi linear.
- Koordinat imajiner memakai `cI + vH/2 - ((y + 0.5)/h)*vH`, sesuai baseline
  repositori dan koreksi pada QnA #9. Menurut QnA #23, gambar boleh berbeda dari
  contoh di `test_cases/` selama hasil serial dan paralel sama, sehingga acuan
  pembandingan adalah hasil serial saat ini.
- Double dipertahankan untuk viewport deep zoom. Smoothing menggunakan
  `pow(log(1+s)/log(1+k), 0.5)` seperti baseline, tanpa pendekatan logaritma.
- Binary memerlukan CPU dan OS yang mendukung AVX2; tidak ada runtime dispatch
  ke renderer scalar pada mesin tanpa AVX2.

## 8. References

1. *IF3130 - Tugas Kecil Sistem Paralel dan Terdistribusi 2026*, bagian III, VI,
   VIII, IX, dan X, termasuk revisi `-O2` untuk AVX2.
2. *IF3130 - QnA Tugas Kecil SisParTer 2026*, FAQ #2 serta QnA #3, #19, #21,
   #22, #23, dan #24.
3. [GCC Optimize Options](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html),
   perilaku `-O0`, `-O2`, dan flag auto-vectorization.
4. [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html),
   tipe register, operasi AVX floating-point, dan AVX2 integer.
5. `src/serial/serial.cpp`, baseline numerik dan palet.
6. `src/open_mp/mp.cpp` dan `src/open_mp/test_openmp.sh`, pola CLI dan pengujian.
7. `src/open-mpi/compare_images.cpp`, pembanding piksel hasil dekode OpenCV.

## 9. How to Run

Prasyarat: CPU x86 dengan AVX2, compiler C++17, GNU Make, `pkg-config`, dan OpenCV.
`clang-format` diperlukan untuk pemeriksaan format. Makefile mendeteksi OpenCV 4 atau 5; versi dapat dipilih
melalui `OPENCV_PKG=opencv4` atau `OPENCV_PKG=opencv5`.

Dari root repositori:

```bash
make build avx2      # serial tanpa optimasi, AVX2 dengan -O2 -mavx2
make test-avx2       # tes regresi: bandingkan gambar serial dan AVX2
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
g++ -O2 -mavx2 avx2.cpp -o avx2 $(pkg-config --cflags --libs opencv4)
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
tag `tucil-3` pada commit final sebelum 7 Oktober 2026 pukul 23.30 WIB
(deadline setelah revisi spesifikasi).

Untuk demo, tampilkan `git status` dan `git log`, lakukan kompilasi, lalu
jalankan dua kasus resmi yang sama pada serial dan AVX2 secara lokal.
Tampilkan gambar, hasil pembandingan, waktu `Processing`, serta beberapa
nilai elemen matriks/piksel yang sama pada kedua gambar (misalnya BGR pada
sudut, pusat, dan tepi setelah dekode). Jelaskan pembagian empat lane, mask
aktif, dan penanganan sisa piksel. Jika video memotong bagian menunggu
eksekusi, timestamp mulai dan selesai harus tetap terlihat. Video seluruh
tugas maksimal 20 menit dan dikumpulkan paling lambat 18 Oktober 2026
pukul 19.30 WIB sesuai spesifikasi.
