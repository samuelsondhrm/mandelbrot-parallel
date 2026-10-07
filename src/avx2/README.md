# Parallelization Report — Mandelbrot with AVX2

## Team information

**Team:** PanitiaLapanganZonaK1 (K01)

| Member | Student ID |
|---|---:|
| Arghawisesa Dwinanda A | 13524100 |
| Samuelson Dharmawan T | 13524001 |
| Neswa Eka Anggara | 13524136 |
| Nicholas Wise Saragih S | 13524037 |

## 1. Introduction

This renderer parallelizes the Mandelbrot pixel calculation with four AVX2
lanes. It generates the image from the command-line parameters; it does not
read an input image. The serial reference is `src/serial/serial.cpp`. Both
programs use `double`, the same coordinate mapping, cardioid and period-2 bulb
checks, smooth coloring, Ember palette, and OpenCV JPG output.

The measured run follows the official seven parameter rows in
[`../../test_cases/TESTCASE.MD`](../../test_cases/TESTCASE.MD). It ran on one
physical host, with the full specified dimensions and iteration counts.

## 2. Theory: SIMD work and limits

Pixels are independent, but the escape-time recurrence within one pixel is
dependent: `z(n+1) = z(n)^2 + c`. The SIMD axis is therefore four adjacent
pixels, not four iterations of one pixel. Each 256-bit `__m256d` holds four
double-precision values. Per-pixel iteration counts vary, so a four-pixel batch
can diverge: a lane that has escaped must be excluded while the remaining lanes
continue.

SIMD does not make the whole renderer four-way vectorized. The escape loop and
per-lane tests are vector operations; smooth-color calculation, palette
interpolation, BGR writes, and `cv::imwrite` are scalar. Each row's last one to
three pixels use the scalar tail. These scalar portions and lane divergence
help explain why measured speedup varies by case.
All seven official widths are divisible by four, so the scalar tail contributes
no work to these benchmark cases; it is exercised by the regression suite.

## 3. Code changes and implementation

### 3.1 Vector batches, masks, and results

`avx2.cpp` includes `<immintrin.h>` and uses four adjacent `double` lanes. For
each batch it first tests the cardioid and period-2 bulb. A fully interior
batch is already black in the zero-initialized output buffer and is skipped.
Other lanes enter the escape-time loop with an active mask. Escaped lanes save
their final `z` and iteration count once, are removed from the mask, and have
their working `z` values zeroed so inactive lanes cannot generate overflow or
NaNs while other lanes continue. Counts default to `k`, which also represents
pixels that never escaped. `_mm256_blendv_epi8` selects the iteration count on
escape; `_mm256_blendv_pd` captures the final vector values. The values are
stored to aligned arrays before the scalar coloring function runs.

Representative recurrence from the source (escape-mask update is immediately
before this block):

```cpp
const __m256d nextR = _mm256_add_pd(_mm256_sub_pd(zr2, zi2), activeCr);
zi = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(two, zr), zi), activeCi);
zr = nextR;
zr2 = _mm256_mul_pd(zr, zr);
zi2 = _mm256_mul_pd(zi, zi);
```

The scalar tail handles widths below four and row remainders of one, two, or
three pixels. `_mm256_zeroupper()` is called before scalar math and after vector
work. There is one compute thread, no MPI/OpenMP, no hand-written assembly, and
no runtime dispatch to a non-AVX2 binary.

### 3.2 Timing boundaries

`Processing` is the program's internal elapsed time around the Mandelbrot
calculation, including output-buffer allocation and scalar coloring.
`Output` is the internal time for JPG encoding/writing. They are reported in
whole milliseconds. Benchmark speedup uses `Processing` only; it excludes JPG
writing.

### 3.3 Build flags

The assignment revision permits `-O2` for AVX2. The benchmark performed a
forced fresh build: serial used `-std=c++17 -Wall -Wextra -Wpedantic` with no
optimization flag; AVX2 used those flags plus `-O2 -mavx2`. The build log in
[`output/build.txt`](output/build.txt) records the actual commands. Thus the
official speedup compares the optimized AVX2 implementation against the
unoptimized serial baseline, not an optimized scalar baseline. Four SIMD lanes
are not a theoretical speedup ceiling for this comparison: compiler
optimization differs between the two binaries, while lane divergence and scalar
work can also reduce the benefit. In particular, the 18.86× `v3_abyss` ratio
comes from a very short interior-only workload and millisecond timing; it is
not evidence of a general 18.86× SIMD gain.

The pre-O2 implementation was already SIMD: explicit AVX2 intrinsics do not
require `-O2` to execute vector instructions. Optimization can reduce surrounding
load/store overhead, improve register allocation, and inline scalar helpers.
The historical improvement is consistent with such overhead being significant,
especially on long escape loops, but no assembly/profile comparison isolates
which optimization caused which gain. The smaller gain for `v2_resolution` is
consistent with scalar coloring and short escape loops limiting the benefit.

## 4. Results and evaluation

### 4.1 Correctness and regression coverage

The full run performed **21 serial/AVX2 pairs** (seven cases × three runs).
Every pair passed `src/open-mpi/compare_images.cpp`: it decodes both JPGs with
OpenCV, requires matching dimensions and type, then checks
`cv::norm(expected, actual, cv::NORM_INF) == 0`. This means the maximum
absolute channel difference is zero and no decoded pixels differ. It verifies
the encoded JPGs after decode, not iteration counters or pre-encoding buffers.

Before the official measurements, `test_avx2.sh` passed these regression
cases:

- Widths 1–9: scalar-only widths, full four-lane batches, and all 1–3 pixel
  scalar-tail lengths.
- Odd height; iteration limits 1 and 2; all-interior, exterior, and mixed
  bulb viewports; deep zoom; and official `v1_sprint`.
- Malformed numeric input, out-of-range parameters, and an unwritable output;
  each must fail with the expected error and no success summary.

`test_benchmark.py` checks the official testcase parser (including deep-zoom
precision), timing parsing, safe refusal of existing destinations, fresh-build
flag rules, and the guarded Make target.

### 4.2 Performance results

The completed benchmark ran on 7 October 2026 on an Intel Core i7-13620H
(10 cores, 16 logical CPUs), 31 GiB RAM, Arch Linux x86_64, GCC 16.2.1, and
OpenCV 5.0.0. Each full official case ran three times, serial then AVX2,
sequentially on the same host. No dedicated warm-up, CPU affinity, or frequency
lock was used. Times are medians of the three program-reported measurements.
`Total` below means median Processing + median Output (not the median of the
per-run sums). Exact aggregates and all raw samples are in
[`output/summary.csv`](output/summary.csv) and
[`output/timings.csv`](output/timings.csv).

| Case | Size | Serial Processing | Serial Output | Serial total | AVX2 O2 Processing | AVX2 Output | AVX2 total | Processing speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_sprint` | 1024×1024 | 384 ms | 2 ms | 386 ms | 70 ms | 2 ms | 72 ms | 5.49× |
| `v2_resolution` | 8192×8192 | 8129 ms | 109 ms | 8238 ms | 3575 ms | 109 ms | 3684 ms | 2.27× |
| `v3_abyss` | 2160×2160 | 132 ms | 7 ms | 139 ms | 7 ms | 7 ms | 14 ms | 18.86× |
| `v4_chaos` | 2160×2160 | 28686 ms | 8 ms | 28694 ms | 3781 ms | 9 ms | 3790 ms | 7.59× |
| `v5_needle` | 4096×4096 | 3424 ms | 26 ms | 3450 ms | 1032 ms | 26 ms | 1058 ms | 3.32× |
| `v6_denormal` | 2160×2160 | 25610 ms | 8 ms | 25618 ms | 3438 ms | 8 ms | 3446 ms | 7.45× |
| `v7_universal` | 8192×8192 | 25097 ms | 96 ms | 25193 ms | 5378 ms | 94 ms | 5472 ms | 4.67× |

`Speedup = median(serial Processing) / median(AVX2 Processing)`. The arithmetic
mean of the seven case speedups is **7.09×**; the minimum is **2.27×** and the
maximum **18.86×**. Output time is intentionally not included.
The median across the seven speedups is **5.49×**. The fastest relative to serial
is `v3_abyss`; the least benefit is `v2_resolution`. These aggregates were
calculated from the CSV component medians, rather than rounded table entries.

#### Case-by-case interpretation

These are hypotheses consistent with the timings, implementation, and visible
outputs; this run did not collect per-pixel iteration counts, counters, cache
misses, or hardware profiles, so the explanations are not causal measurements.

| Case | Result | Case-specific interpretation (hypothesis) |
|---|---|---|
| `v1_sprint` | 384 → 70 ms, 5.49× | The 1024² image has a clear escape boundary and enough per-pixel work to amortize four-lane setup. Unequal escape depths still leave some lanes waiting, and scalar coloring remains. |
| `v2_resolution` | 8129 → 3575 ms, 2.27× | The image is very large but the inspected output is nearly flat orange, consistent with a broad quick-escape region. Short recurrences leave coordinate setup, scalar coloring and memory traffic a larger share of Processing. This workload has the lowest observed speedup. |
| `v3_abyss` | 132 → 7 ms, 18.86× | The inspected image is black and the view is inside the main cardioid, so the cardioid shortcut avoids iterative escape work. The seven-millisecond AVX2 time is near the timer's coarse whole-ms scale; the ratio is particularly noise-sensitive and not representative of iterative fractals. |
| `v4_chaos` | 28686 → 3781 ms, 7.59× | The inspected deep-zoom image has a small central island in a mostly pale field. Long/unequal recurrences in the detailed region offer substantial vectorizable work; divergent lane completion and scalar coloring remain. |
| `v5_needle` | 3424 → 1032 ms, 3.32× | The inspected 4096² image is nearly uniform orange. A large area with similar quick escapes may make the per-batch and scalar costs relatively visible; the measurement does not include iteration-distribution data to verify this. |
| `v6_denormal` | 25610 → 3438 ms, 7.45× | The inspected image is mostly pale yellow with low-contrast detail. The deep-zoom parameter can make boundary pixels expensive even when the visible structure is small; SIMD benefits from those long recurrences, subject to lane divergence. |
| `v7_universal` | 25097 → 5378 ms, 4.67× | In the inspected 8192² image, bright fractal structure is concentrated toward the upper-left against a broad orange field. Uneven work across pixels may cause lane divergence; this large image also retains scalar coloring and memory costs. |

### 4.3 Historical pre-O2 comparison

The original `output/` directory contained the same 82 files as the existing
`output-pre-o2/` archive; their SHA-256 manifests were verified equal before
the successful run was promoted. The old `output/` was retained as
[`output-legacy-pre-o2/`](output-legacy-pre-o2/). The incomplete
[`output-o2/`](output-o2/) was also left untouched. Its existing contents do
not have a `summary.csv` and are not the final evidence.

Comparing AVX2 Processing medians in `output-pre-o2/summary.csv` and the current
`output/summary.csv` gives historical pre/current ratios of **1.86×–4.71×**
and observed time reductions of **46.2%–78.8%**:

| Case | Pre-O2 AVX2 | Current AVX2 O2 | Pre/current ratio | Observed reduction |
|---|---:|---:|---:|---:|
| `v1_sprint` | 274 ms | 70 ms | 3.91× | 74.5% |
| `v2_resolution` | 6640 ms | 3575 ms | 1.86× | 46.2% |
| `v3_abyss` | 33 ms | 7 ms | 4.71× | 78.8% |
| `v4_chaos` | 16482 ms | 3781 ms | 4.36× | 77.1% |
| `v5_needle` | 2435 ms | 1032 ms | 2.36× | 57.6% |
| `v6_denormal` | 15721 ms | 3438 ms | 4.57× | 78.1% |
| `v7_universal` | 18618 ms | 5378 ms | 3.46× | 71.1% |

This is an observational comparison of two benchmark runs, not an isolated
causal estimate of `-O2`; run conditions and other sources of variation were
not controlled between the runs.

### 4.4 Visual inspection and image comparison

All seven serial JPGs were opened and visually inspected. The corresponding
AVX2 images were compared after decode for each of the 21 runs. Every serial
and AVX2 pair has the same listed dimensions, maximum absolute channel
difference **0**, and **0 differing pixels**. The observations below describe
the actual displayed images, not only the parameter labels. The exact image
pairs are in [`output/images/`](output/images/).

| Case | Serial / AVX2 dimensions | Max channel difference | Differing pixels | Observed image appearance |
|---|---:|---:|---:|---|
| `v1_sprint` | 1024×1024 / 1024×1024 | 0 | 0 / 1,048,576 | Golden/orange region narrows downward to a point; detailed bright fractal edges and dark interior cutouts stand out against black. |
| `v2_resolution` | 8192×8192 / 8192×8192 | 0 | 0 / 67,108,864 | Almost uniform orange field, with only subtle faint bands and tonal changes; no prominent large-scale boundary is visible. |
| `v3_abyss` | 2160×2160 / 2160×2160 | 0 | 0 / 4,665,600 | Uniform black across the frame. |
| `v4_chaos` | 2160×2160 / 2160×2160 | 0 | 0 / 4,665,600 | Pale gold field with a small, faint textured/fractal island near the center. |
| `v5_needle` | 4096×4096 / 4096×4096 | 0 | 0 / 16,777,216 | Nearly uniform orange field; no large boundary or prominent structure is visible at this full-image scale. |
| `v6_denormal` | 2160×2160 / 2160×2160 | 0 | 0 / 4,665,600 | Mostly pale yellow field, with very subtle low-contrast mottling and small faint details. |
| `v7_universal` | 8192×8192 / 8192×8192 | 0 | 0 / 67,108,864 | Orange field with intricate bright fractal branches/spirals clustered in the upper-left quadrant. |

Representative pairs show identical renderings; there are no visible differences
to attribute to SIMD. These links point to local, deliberately uncommitted
benchmark evidence, so they are available in this working repository but not
in a fresh checkout of the submission commit.

| Case | Serial | AVX2 |
|---|---|---|
| Normal zoom: sprint | ![Serial sprint](output/images/v1_sprint_serial.jpg) | ![AVX2 sprint](output/images/v1_sprint_avx2.jpg) |
| Deep zoom: chaos | ![Serial chaos](output/images/v4_chaos_serial.jpg) | ![AVX2 chaos](output/images/v4_chaos_avx2.jpg) |
| Large resolution: universal | ![Serial universal](output/images/v7_universal_serial.jpg) | ![AVX2 universal](output/images/v7_universal_avx2.jpg) |

Other pairs: [resolution serial](output/images/v2_resolution_serial.jpg) /
[AVX2](output/images/v2_resolution_avx2.jpg),
[abyss serial](output/images/v3_abyss_serial.jpg) /
[AVX2](output/images/v3_abyss_avx2.jpg),
[needle serial](output/images/v5_needle_serial.jpg) /
[AVX2](output/images/v5_needle_avx2.jpg), and
[denormal serial](output/images/v6_denormal_serial.jpg) /
[AVX2](output/images/v6_denormal_avx2.jpg).

Demo samples use decoded OpenCV BGR order. Coordinate convention: top-left is
`(x=0,y=0)`, center is `(x=floor(w/2), y=floor(h/2))`, and bottom-right is
`(x=w-1,y=h-1)`. The serial and AVX2 samples are identical:

| Case | Processing serial / AVX2 | Top-left BGR | Center BGR | Bottom-right BGR |
|---|---:|---|---|---|
| `v1_sprint` | 384 / 70 ms | `(0,1,0)` | `(57,187,252)` at `(512,512)` | `(0,0,0)` |
| `v4_chaos` | 28686 / 3781 ms | `(124,223,255)` | `(149,231,255)` at `(1080,1080)` | `(124,223,255)` |

### 4.5 Discussion and limitations

The results confirm decoded output agreement for the tested inputs and a
Processing improvement in this one host/run comparison. They do not establish
that AVX2 will be faster by the same factor on another CPU, compiler, OpenCV
build, or system load. Only three samples per case were taken; there was no
dedicated warm-up, core pinning, frequency control, or error-bar analysis.
The serial executable is intentionally unoptimized while AVX2 is `-O2`, so
the speedup combines vectorization and different compiler optimization levels.
No isolated scalar `-O2` baseline was measured. Decoded JPG equality also does
not prove equality of intermediate floating-point states or iteration counts.
The AVX2 binary requires AVX2 support; it has no runtime fallback.

## 5. Conclusion

The implementation processes four neighboring pixels with AVX2 intrinsics,
per-lane activity tracking, and scalar handling for coloring and row tails. All
21 full official serial/AVX2 image pairs decoded identically. On the measured
Intel Core i7-13620H run, Processing speedup ranged from 2.27× to 18.86×, with
7.09× arithmetic mean; the extreme `v3_abyss` ratio is a short, interior-only
case and should not be treated as representative. The historical pre/post
ratios are observational rather than controlled causal estimates.

## 6. References

1. *IF3130 — Tugas Kecil Sistem Paralel dan Terdistribusi 2026*, AVX2 section
   and 6 October 2026 revision permitting `-O2` for AVX2.
2. `src/serial/serial.cpp`, numerical baseline and palette.
3. `src/avx2/avx2.cpp`, AVX2 implementation and timing boundaries.
4. `src/avx2/test_avx2.sh` and `src/avx2/benchmark_avx2.py`, regression and
   official benchmark procedures.
5. `src/open-mpi/compare_images.cpp`, decoded-image size, type, and pixel
   comparison.
6. [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html).
7. [GCC Optimize Options](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html).

## 7. How to build, run, and demo

Requirements: x86 CPU and OS with AVX2, C++17 compiler, GNU Make, `pkg-config`,
and OpenCV development headers/libraries for `core` and `imgcodecs`.
Benchmark scripts, `TESTING.md`, new output artifacts, and Makefile convenience
changes are retained locally rather than included in the submission commit.
The standalone compile command below does not depend on those local helpers.

From the repository root, build and test:

```bash
make build avx2 src/open-mpi/compare_images
make test-avx2
python3 -B src/avx2/test_benchmark.py
make benchmark-avx2 # local helper; refuses existing output instead of overwriting
```

Standalone compilation from `src/avx2/` (use the pkg-config package installed
on the system):

```bash
g++ -std=c++17 -Wall -Wextra -Wpedantic -O2 -mavx2 avx2.cpp \
  -o avx2 $(pkg-config --cflags --libs opencv4)
./avx2 <w> <h> <k> <cR> <cI> <vW> demo.jpg > demo.txt
```

For the two demo cases, from the repository root:

```bash
git status
git log --oneline
make build avx2 src/open-mpi/compare_images
./src/serial/serial 1024 1024 1000 -0.75 0.1 0.1 /tmp/v1-serial.jpg > /tmp/v1-serial.txt
./src/avx2/avx2 1024 1024 1000 -0.75 0.1 0.1 /tmp/v1-avx2.jpg > /tmp/v1-avx2.txt
./src/open-mpi/compare_images /tmp/v1-serial.jpg /tmp/v1-avx2.jpg
./src/serial/serial 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 /tmp/v4-serial.jpg > /tmp/v4-serial.txt
./src/avx2/avx2 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 /tmp/v4-avx2.jpg > /tmp/v4-avx2.txt
./src/open-mpi/compare_images /tmp/v4-serial.jpg /tmp/v4-avx2.jpg
```

`Processing` is printed in each text report; the BGR samples and coordinates
for these exact demo images are in section 4.4. AVX2 assignment deadline:
7 October 2026 at 23:30 WIB.
The PDF requires the release tag `tucil-3` for submission; no tag is created or
moved by this verification. The asynchronous demo covers two identical official
cases for serial and AVX2, shows images, pixel samples and computation times,
and must retain start/end timestamps if waiting is edited out. The whole demo
video is limited to 20 minutes and due 18 October 2026 at 19:30 WIB.
