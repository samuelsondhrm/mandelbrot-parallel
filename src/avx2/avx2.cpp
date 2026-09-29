#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

using namespace std;

struct Image {
    int w, h, c;
    std::vector<unsigned char> p;
    unsigned char *at(int x, int y) {
        return &p[(static_cast<size_t>(y) * w + x) * c];
    }
    const unsigned char *at(int x, int y) const {
        return &p[(static_cast<size_t>(y) * w + x) * c];
    }
    unsigned char &at(int x, int y, int ch) { return at(x, y)[ch]; }
    const unsigned char &at(int x, int y, int ch) const { return at(x, y)[ch]; }
};

Image makeImage(int w, int h, int c, unsigned char fill = 0) {
    return Image{
        w, h, c,
        std::vector<unsigned char>(static_cast<size_t>(w) * h * c, fill)};
}

bool saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC3,
                const_cast<unsigned char *>(img.p.data()));
    return cv::imwrite(f, mat);
}

inline void getColorPalete(double t, unsigned char &r, unsigned char &g,
                           unsigned char &b) {
    static const double stops[5][3] = {{5.0, 5.0, 30.0},
                                       {120.0, 20.0, 110.0},
                                       {230.0, 80.0, 40.0},
                                       {255.0, 200.0, 60.0},
                                       {255.0, 255.0, 220.0}};
    double pos = t * 4.0;
    int i = static_cast<int>(pos);
    if (i > 3) {
        i = 3;
    }
    double f = pos - i;
    r = static_cast<unsigned char>(stops[i][0] +
                                   (stops[i + 1][0] - stops[i][0]) * f);
    g = static_cast<unsigned char>(stops[i][1] +
                                   (stops[i + 1][1] - stops[i][1]) * f);
    b = static_cast<unsigned char>(stops[i][2] +
                                   (stops[i + 1][2] - stops[i][2]) * f);
}

// The scalar tail and vector lanes share the exact serial coloring formula.
void colorPixel(unsigned char *pixel, int n, int k, double zr, double zi,
                double logLimit) {
    unsigned char r = 0, g = 0, b = 0;
    if (n < k) {
        double abs_z = std::sqrt(zr * zr + zi * zi);
        double smooth =
            static_cast<double>(n) - std::log2(std::log(abs_z)) + 4.0;
        double t = std::pow(std::log(1.0 + smooth) / logLimit, 0.5);
        t = std::min(1.0, std::max(0.0, t));
        getColorPalete(t, r, g, b);
    }
    pixel[2] = r;
    pixel[1] = g;
    pixel[0] = b;
}

Image mandelbrot(int w, int h, int k, double cR, double cI, double vW) {
    Image out = makeImage(w, h, 3);
    const double logLimit = std::log(1.0 + k);
    const double vH = vW * static_cast<double>(h) / static_cast<double>(w);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d four = _mm256_set1_pd(4.0);
    const __m256d quarter = _mm256_set1_pd(0.25);
    const __m256d bulbRadius = _mm256_set1_pd(0.0625);
    const __m256d width = _mm256_set1_pd(static_cast<double>(w));
    const __m256d viewWidth = _mm256_set1_pd(vW);
    const __m256d left = _mm256_set1_pd(cR - vW / 2.0);
    const __m256i limit = _mm256_set1_epi64x(k);
    const __m256d all = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));

    for (int y = 0; y < h; ++y) {
        const double ciScalar = cI + vH / 2.0 - ((y + 0.5) / h) * vH;
        const __m256d ci = _mm256_set1_pd(ciScalar);
        const __m256d ci2 = _mm256_mul_pd(ci, ci);
        int x = 0;
        for (; x <= w - 4; x += 4) {
            // Preserve divide-then-multiply order from the serial coordinates.
            const __m256d positions =
                _mm256_setr_pd(x + 0.5, x + 1.5, x + 2.5, x + 3.5);
            const __m256d cr = _mm256_add_pd(
                left,
                _mm256_mul_pd(_mm256_div_pd(positions, width), viewWidth));
            const __m256d offset = _mm256_sub_pd(cr, quarter);
            const __m256d q = _mm256_add_pd(_mm256_mul_pd(offset, offset), ci2);
            const __m256d cardioid =
                _mm256_cmp_pd(_mm256_mul_pd(q, _mm256_add_pd(q, offset)),
                              _mm256_mul_pd(quarter, ci2), _CMP_LE_OQ);
            const __m256d bulbOffset = _mm256_add_pd(cr, one);
            const __m256d bulb = _mm256_cmp_pd(
                _mm256_add_pd(_mm256_mul_pd(bulbOffset, bulbOffset), ci2),
                bulbRadius, _CMP_LE_OQ);
            const __m256d interior = _mm256_or_pd(cardioid, bulb);
            __m256d active = _mm256_andnot_pd(interior, all);
            if (_mm256_movemask_pd(active) == 0) {
                continue; // The output buffer is already black.
            }
            // Counts stay at k unless a lane escapes before the limit.
            __m256i counts = limit;
            __m256d escapedR = zero, escapedI = zero;
            __m256d zr = zero, zi = zero;
            __m256d zr2 = zero, zi2 = zero;
            __m256d activeCr = _mm256_and_pd(cr, active);
            __m256d activeCi = _mm256_and_pd(ci, active);
            int activeBits = _mm256_movemask_pd(active);
            for (int iteration = 0; iteration < k; ++iteration) {
                const __m256d inside =
                    _mm256_cmp_pd(_mm256_add_pd(zr2, zi2), four, _CMP_LE_OQ);
                const int nextBits = _mm256_movemask_pd(inside) & activeBits;
                if (nextBits != activeBits) {
                    // Save final z and iteration only when a lane first
                    // escapes.
                    const __m256d escaped = _mm256_andnot_pd(inside, active);
                    escapedR = _mm256_blendv_pd(escapedR, zr, escaped);
                    escapedI = _mm256_blendv_pd(escapedI, zi, escaped);
                    counts = _mm256_blendv_epi8(counts,
                                                _mm256_set1_epi64x(iteration),
                                                _mm256_castpd_si256(escaped));
                    active = _mm256_and_pd(active, inside);
                    activeBits = nextBits;
                    if (activeBits == 0) {
                        break;
                    }
                    // Keep inactive lanes at z=c=0 to avoid overflow/NaNs.
                    zr = _mm256_and_pd(zr, active);
                    zi = _mm256_and_pd(zi, active);
                    zr2 = _mm256_and_pd(zr2, active);
                    zi2 = _mm256_and_pd(zi2, active);
                    activeCr = _mm256_and_pd(activeCr, active);
                    activeCi = _mm256_and_pd(activeCi, active);
                }
                const __m256d nextR =
                    _mm256_add_pd(_mm256_sub_pd(zr2, zi2), activeCr);
                zi = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(two, zr), zi),
                                   activeCi);
                zr = nextR;
                zr2 = _mm256_mul_pd(zr, zr);
                zi2 = _mm256_mul_pd(zi, zi);
            }
            alignas(32) double finalR[4], finalI[4];
            alignas(32) std::int64_t iterations[4];
            _mm256_store_pd(finalR, escapedR);
            _mm256_store_pd(finalI, escapedI);
            _mm256_store_si256(reinterpret_cast<__m256i *>(iterations), counts);
            // libm may use legacy SSE. Avoid AVX/SSE transition penalties
            // before scalar coloring; all live vector values are materialized.
            _mm256_zeroupper();
            for (int lane = 0; lane < 4; ++lane) {
                colorPixel(out.at(x + lane, y),
                           static_cast<int>(iterations[lane]), k, finalR[lane],
                           finalI[lane], logLimit);
            }
        }
        _mm256_zeroupper();
        for (; x < w; ++x) {
            const double cr = cR - vW / 2.0 + ((x + 0.5) / w) * vW;
            const double ci = ciScalar;
            double zr = 0.0, zi = 0.0;
            int n = 0;
            const double q = (cr - 0.25) * (cr - 0.25) + ci * ci;
            if (q * (q + (cr - 0.25)) <= 0.25 * (ci * ci) ||
                (cr + 1.0) * (cr + 1.0) + ci * ci <= 0.0625) {
                n = k;
            }
            while (zr * zr + zi * zi <= 4.0 && n < k) {
                double temp = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = temp;
                ++n;
            }
            colorPixel(out.at(x, y), n, k, zr, zi, logLimit);
        }
    }
    _mm256_zeroupper();
    return out;
}

int main(int argc, char *argv[]) {
    if (argc != 8) {
        std::cerr << "Usage: ./avx2 <w> <h> <k> <cR> <cI> <vW> <output.jpg> "
                     "> <output.txt>\n";
        return 1;
    }

    int w, h, k;
    double cR, cI, vW;
    try {
        size_t parsed;
        w = std::stoi(argv[1], &parsed);
        if (argv[1][parsed] != '\0')
            throw std::invalid_argument("w");
        h = std::stoi(argv[2], &parsed);
        if (argv[2][parsed] != '\0')
            throw std::invalid_argument("h");
        k = std::stoi(argv[3], &parsed);
        if (argv[3][parsed] != '\0')
            throw std::invalid_argument("k");
        cR = std::stod(argv[4], &parsed);
        if (argv[4][parsed] != '\0')
            throw std::invalid_argument("cR");
        cI = std::stod(argv[5], &parsed);
        if (argv[5][parsed] != '\0')
            throw std::invalid_argument("cI");
        vW = std::stod(argv[6], &parsed);
        if (argv[6][parsed] != '\0')
            throw std::invalid_argument("vW");
    } catch (const std::exception &) {
        std::cerr << "Error: invalid numeric input.\n";
        return 1;
    }
    std::string outputFile = argv[7];

    if (w <= 0 || h <= 0 || k <= 0 || !std::isfinite(cR) ||
        !std::isfinite(cI) || !std::isfinite(vW) || cR < -2.0 || cR > 2.0 ||
        cI < -2.0 || cI > 2.0 || vW <= 0.0 || vW > 2.25) {
        std::cerr << "Error: parameters out of range\n";
        return 1;
    }

    const size_t maxBytes = std::vector<unsigned char>().max_size();
    if (static_cast<size_t>(w) > maxBytes / 3 / static_cast<size_t>(h)) {
        std::cerr << "Error: image dimensions too large.\n";
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Image res;
    try {
        res = mandelbrot(w, h, k, cR, cI, vW);
    } catch (const std::exception &) {
        std::cerr << "Error: failed to allocate image.\n";
        return 1;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    bool writeSucceeded = false;
    try {
        writeSucceeded = saveJPG(res, outputFile);
    } catch (const cv::Exception &) {
        writeSucceeded = false;
    }
    auto t2 = std::chrono::high_resolution_clock::now();

    if (!writeSucceeded) {
        std::cerr << "Error: failed to write JPG.\n";
        return 1;
    }

    auto tProc =
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    auto tOutput =
        std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

    std::cout
        << "================ Mandelbrot Fractal Rendering ================\n";
    std::cout << "Program Type : AVX2\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Width        : " << w << "\n";
    std::cout << "Height       : " << h << "\n";
    std::cout << "Max Iteration: " << k << "\n";
    std::cout << "Center Real  : " << cR << "\n";
    std::cout << "Center Imag  : " << cI << "\n";
    std::cout << "View Width   : " << vW << "\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << "  Processing : " << tProc << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";
}
