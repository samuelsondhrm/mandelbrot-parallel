# Hasil CUDA (3 pengukuran per kasus)

Median komponen dalam milidetik, serial dan CUDA dijalankan pada host yang sama.
Total kolom adalah penjumlahan median Processing + median Output, bukan median
dari total tiap proses. Speedup memakai Processing saja.

| Kasus | Serial Processing | Serial Output | Serial total | CUDA Processing | CUDA Output | CUDA total | Kernel | Memcpy | Speedup | JPG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| v1_sprint | 353 | 2 | 355 | 23 | 2 | 25 | 21 | 0 | 15.35x | identical |
| v2_resolution | 8344 | 111 | 8455 | 360 | 116 | 476 | 273 | 16 | 23.18x | identical |
| v3_abyss | 131 | 7 | 138 | 8 | 7 | 15 | 2 | 1 | 16.38x | identical |
| v4_chaos | 28815 | 8 | 28823 | 605 | 9 | 614 | 598 | 1 | 47.63x | identical |
| v5_needle | 3467 | 27 | 3494 | 126 | 28 | 154 | 105 | 4 | 27.52x | identical |
| v6_denormal | 26693 | 9 | 26702 | 573 | 8 | 581 | 566 | 1 | 46.58x | identical |
| v7_universal | 27937 | 109 | 28046 | 760 | 111 | 871 | 675 | 16 | 36.76x | identical |

Across the seven case-level Processing speedups, min=15.347826x, max=47.628099x,
median=27.515873x, arithmetic mean=30.484061x. These aggregates are computed
from exact medians in measurements.csv before display rounding. See summary.csv
for exact component values and measurements.csv for all 21 raw measurements.

Median CUDA Processing includes allocation, kernel execution/synchronization,
device-to-host copy, and free. Kernel and Memcpy are subcomponents and do not
sum to Processing because allocation/free are included and each timer rounds to
whole milliseconds. CUDA initialization is outside Processing. Output measures
CPU OpenCV JPG encoding/writing only.
