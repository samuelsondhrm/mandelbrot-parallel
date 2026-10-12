#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

// Hentikan program jika pemanggilan CUDA gagal.
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << "\n";    \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

using Clock = std::chrono::steady_clock;

long long elapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
        .count();
}

// image struct
struct Image {
    int w, h, c;
    std::vector<unsigned char> p;
};

Image makeImage(int w, int h, int c, unsigned char fill = 0) {
    return Image{
        w, h, c,
        std::vector<unsigned char>(static_cast<size_t>(w) * h * c, fill)};
}

bool saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC3,
                const_cast<unsigned char *>(img.p.data()));
    try {
        return cv::imwrite(f, mat);
    } catch (const cv::Exception &) {
        return false;
    }
}

// Palet Ember yang sama dengan serial, disimpan di constant memory GPU.
__constant__ double palette[5][3] = {{5.0, 5.0, 30.0},
                                     {120.0, 20.0, 110.0},
                                     {230.0, 80.0, 40.0},
                                     {255.0, 200.0, 60.0},
                                     {255.0, 255.0, 220.0}};

__device__ void getColorPalete(double t, unsigned char &r, unsigned char &g,
                               unsigned char &b) {
    double pos = t * 4.0;
    int i = static_cast<int>(pos);
    if (i > 3) {
        i = 3;
    }
    double f = pos - i;
    r = static_cast<unsigned char>(palette[i][0] +
                                   (palette[i + 1][0] - palette[i][0]) * f);
    g = static_cast<unsigned char>(palette[i][1] +
                                   (palette[i + 1][1] - palette[i][1]) * f);
    b = static_cast<unsigned char>(palette[i][2] +
                                   (palette[i + 1][2] - palette[i][2]) * f);
}

// Satu thread menghitung satu piksel (x, y).
__global__ void mandelbrotKernel(unsigned char *pixels, int w, int h, int k,
                                 double cR, double cI, double vW, double vH) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    // Blok di tepi gambar bisa memiliki thread di luar gambar.
    if (x >= w || y >= h) {
        return;
    }

    double cr = cR - vW / 2.0 + ((x + 0.5) / w) * vW;
    double ci = cI + vH / 2.0 - ((y + 0.5) / h) * vH;

    int n = 0;
    double zr = 0.0;
    double zi = 0.0;
    double q = (cr - 0.25) * (cr - 0.25) + (ci * ci);
    if (q * (q + (cr - 0.25)) <= 0.25 * (ci * ci)) {
        n = k;
    } else if ((cr + 1.0) * (cr + 1.0) + (ci * ci) <= 0.0625) {
        n = k;
    }

    while (zr * zr + zi * zi <= 4.0 && n < k) {
        double temp = zr * zr - zi * zi + cr;
        zi = 2.0 * zr * zi + ci;
        zr = temp;
        n++;
    }

    unsigned char r = 0, g = 0, b = 0;
    if (n < k) {
        double abs_z = sqrt(zr * zr + zi * zi);
        double s = (double)n - log2(log(abs_z)) + 4.0;
        double t = pow(log(1.0 + s) / log(1.0 + k), 0.5);
        t = fmin(1.0, fmax(0.0, t));
        getColorPalete(t, r, g, b);
    }

    // Tiap thread menulis 3 byte miliknya sendiri, jadi tidak perlu lock.
    size_t idx = (static_cast<size_t>(y) * w + x) * 3;
    pixels[idx + 0] = b;
    pixels[idx + 1] = g;
    pixels[idx + 2] = r;
}

Image mandelbrot(int w, int h, int k, double cR, double cI, double vW,
                 long long &allocMs, long long &kernelMs, long long &copyMs,
                 long long &freeMs) {
    Image out = makeImage(w, h, 3);
    double vH = vW * (double)h / (double)w;
    size_t bytes = out.p.size();

    unsigned char *d_pixels;
    auto a0 = Clock::now();
    CUDA_CHECK(cudaMalloc(&d_pixels, bytes));
    auto a1 = Clock::now();

    // 32 x 8 = 256 thread per blok; grid menutupi seluruh gambar.
    dim3 threads(32, 8);
    dim3 blocks((w - 1) / threads.x + 1, (h - 1) / threads.y + 1);

    auto k0 = Clock::now();
    mandelbrotKernel<<<blocks, threads>>>(d_pixels, w, h, k, cR, cI, vW, vH);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto k1 = Clock::now();
    CUDA_CHECK(
        cudaMemcpy(out.p.data(), d_pixels, bytes, cudaMemcpyDeviceToHost));
    auto k2 = Clock::now();
    auto f0 = Clock::now();
    CUDA_CHECK(cudaFree(d_pixels));
    auto f1 = Clock::now();

    allocMs = elapsedMs(a0, a1);
    kernelMs = elapsedMs(k0, k1);
    copyMs = elapsedMs(k1, k2);
    freeMs = elapsedMs(f0, f1);
    return out;
}

int main(int argc, char *argv[]) {
    if (argc != 8) {
        std::cerr << "Usage: ./cuda <w> <h> <k> <cR> <cI> <vW> <output.jpg> "
                     "> <output.txt>\n";
        return 1;
    }

    int w, h, k;
    double cR, cI, vW;
    try {
        size_t consumed = 0;
        w = std::stoi(argv[1], &consumed);
        if (consumed != std::string(argv[1]).size())
            throw std::invalid_argument("w");
        h = std::stoi(argv[2], &consumed);
        if (consumed != std::string(argv[2]).size())
            throw std::invalid_argument("h");
        k = std::stoi(argv[3], &consumed);
        if (consumed != std::string(argv[3]).size())
            throw std::invalid_argument("k");
        cR = std::stod(argv[4], &consumed);
        if (consumed != std::string(argv[4]).size())
            throw std::invalid_argument("cR");
        cI = std::stod(argv[5], &consumed);
        if (consumed != std::string(argv[5]).size())
            throw std::invalid_argument("cI");
        vW = std::stod(argv[6], &consumed);
        if (consumed != std::string(argv[6]).size())
            throw std::invalid_argument("vW");
    } catch (const std::exception &) {
        std::cerr << "Error: invalid numeric input.\n";
        return 1;
    }
    std::string outputFile = argv[7];

    // Ditulis dengan negasi agar NaN juga ditolak.
    if (w <= 0 || h <= 0 || k <= 0 || !(cR >= -2.0 && cR <= 2.0) ||
        !(cI >= -2.0 && cI <= 2.0) || !(vW > 0.0 && vW <= 2.25)) {
        std::cerr << "Error: parameters out of range.\n";
        return 1;
    }
    if (static_cast<size_t>(w) >
        std::vector<unsigned char>().max_size() / 3 / static_cast<size_t>(h)) {
        std::cerr << "Error: image dimensions overflow.\n";
        return 1;
    }

    // Inisialisasi context CUDA di luar timer.
    CUDA_CHECK(cudaFree(0));

    long long tAlloc = 0, tKernel = 0, tCopy = 0, tFree = 0;
    auto t0 = Clock::now();
    Image res = mandelbrot(w, h, k, cR, cI, vW, tAlloc, tKernel, tCopy, tFree);
    auto t1 = Clock::now();
    if (!saveJPG(res, outputFile)) {
        std::cerr << "Error: failed to write JPG.\n";
        return 1;
    }
    auto t2 = Clock::now();

    long long tProc = elapsedMs(t0, t1);
    long long tOutput = elapsedMs(t1, t2);

    std::cout
        << "================ Mandelbrot Fractal Rendering ================\n";
    std::cout << "Program Type : CUDA\n";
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
    std::cout << "    Alloc    : " << tAlloc << "\n";
    std::cout << "    Kernel   : " << tKernel << "\n";
    std::cout << "    Memcpy   : " << tCopy << "\n";
    std::cout << "    Free     : " << tFree << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";
    return 0;
}
