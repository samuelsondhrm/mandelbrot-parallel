#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

using namespace std;

struct Image {
    int w, h, c;
    std::vector<unsigned char> p;
    unsigned char *at(int x, int y) { return &p[(y * w + x) * c]; }
    const unsigned char *at(int x, int y) const { return &p[(y * w + x) * c]; }
    unsigned char &at(int x, int y, int ch) { return at(x, y)[ch]; }
    const unsigned char &at(int x, int y, int ch) const { return at(x, y)[ch]; }
};

Image makeImage(int w, int h, int c, unsigned char fill = 0) {
    return Image{w, h, c, std::vector<unsigned char>(w * h * c, fill)};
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

Image mandelbrot(int w, int h, int k, double cR, double cI, double vW) {
    Image out = makeImage(w, h, 3);
    double vH = vW * (double)h / (double)w;

#pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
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
                double abs_z = std::sqrt(zr * zr + zi * zi);
                double s = (double)n - std::log2(std::log(abs_z)) + 4.0;
                double t = std::pow(std::log(1.0 + s) / std::log(1.0 + k), 0.5);

                t = std::min(1.0, std::max(0.0, t));

                getColorPalete(t, r, g, b);
            }

            out.at(x, y, 2) = r;
            out.at(x, y, 1) = g;
            out.at(x, y, 0) = b;
        }
    }
    return out;
}

int main(int argc, char *argv[]) {
    if (argc < 8) {
        std::cerr << "Usage: ./mp <w> <h> <k> <cR> <cI> <vW> <output.jpg> "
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

    if (w <= 0 || h <= 0 || k <= 0 || vW <= 0.0) {
        std::cerr << "Error: w, h, k, vW must be > 0\n";
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Image res = mandelbrot(w, h, k, cR, cI, vW);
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
    std::cout << "Program Type : OpenMP\n";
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
