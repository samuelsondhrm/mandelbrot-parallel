# Serial Mandelbrot baseline

`serial.cpp` is the reference implementation used by the Open MPI, OpenMP,
AVX2, and CUDA versions. It computes every pixel in nested row/column loops,
uses `double` precision and the shared Ember palette, then writes a JPG through
OpenCV. Pixel color is stored in BGR channel order.

## Build and run

From the repository root:

```bash
make build
./src/serial/serial <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

The argument order is width, height, maximum iterations, real and imaginary
center coordinates, viewport width, and output filename. The intended ranges
are `w, h, k > 0`, `-2 <= cR, cI <= 2`, and `0 < vW <= 2.25`; the serial
program itself checks only that `w`, `h`, `k`, and `vW` are positive. Viewport
height is derived as `vH = vW * h / w`, preserving the image aspect ratio.

For CUDA matched-optimization comparisons, build the serial baseline with
`make build-o3`; the regular `make build` target retains the assignment's
default serial compiler flags. AVX2 keeps its separately specified `-O2
-mavx2` profile.

## Timing and output

`Processing` measures `mandelbrot()` including allocation and zero-initializing
the CPU image buffer and computing all pixels. `Output` measures JPG writing
with `cv::imwrite`; process startup and argument parsing are outside both
timers. Both values are reported in whole milliseconds on stdout. Redirecting
stdout to `<output.txt>` captures that report; the JPG is written to the
filename supplied as the final argument.

The renderer maps each pixel center into the complex viewport, iterates
`z = z*z + c` up to `k` or until `|z| > 2`, and uses cardioid/period-2 bulb
shortcuts. Escaped pixels receive smooth Ember colors; pixels that do not
escape are black. Parallel implementations use this source as their
correctness baseline.
