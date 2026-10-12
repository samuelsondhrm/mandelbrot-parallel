# Hasil CUDA (3 pengukuran per kasus)

End-to-end Processing speedup; serial and CUDA are both -O3.
Kernel reports the parallel kernel stage separately from allocation/copy/free overhead.

| Kasus | Serial Processing (ms) | CUDA Processing (ms) | Processing speedup | Alloc (ms) | Kernel (ms) | Memcpy (ms) | Free (ms) | Piksel JPG |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v1_sprint | 141 | 22 | 6.41x | 0 | 21 | 0 | 0 | identik |
| v2_resolution | 4101 | 331 | 12.39x | 0 | 249 | 15 | 0 | identik |
| v3_abyss | 17 | 8 | 2.12x | 0 | 2 | 1 | 0 | identik |
| v4_chaos | 12010 | 582 | 20.64x | 0 | 576 | 1 | 0 | identik |
| v5_needle | 1638 | 126 | 13.00x | 0 | 105 | 4 | 0 | identik |
| v6_denormal | 11201 | 562 | 19.93x | 0 | 556 | 1 | 0 | identik |
| v7_universal | 12690 | 767 | 16.54x | 0 | 688 | 15 | 0 | identik |
