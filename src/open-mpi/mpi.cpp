#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <mpi.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

using namespace std;

inline void getColorPalete(double t, unsigned char &r, unsigned char &g,
                           unsigned char &b) {
    if (t <= 0.15) {
        double ratio = t / 0.15;
        r = 255;
        g = static_cast<unsigned char>(255.0 * (1.0 - 0.20 * ratio));
        b = static_cast<unsigned char>(255.0 * (1.0 - ratio));
    } else if (t <= 0.33) {
        double ratio = (t - 0.15) / 0.18;
        r = static_cast<unsigned char>(255.0 * (1.0 - 0.47 * ratio));
        g = static_cast<unsigned char>(255.0 * (0.80 - 0.68 * ratio));
        b = static_cast<unsigned char>(255.0 * (0.75 * ratio));
    } else if (t <= 0.67) {
        double ratio = (t - 0.33) / 0.34;
        r = static_cast<unsigned char>(255.0 * 0.53 * (1.0 - ratio));
        g = static_cast<unsigned char>(255.0 * 0.12 * (1.0 - ratio));
        b = static_cast<unsigned char>(255.0 * (0.75 - 0.15 * ratio));
    } else if (t <= 0.85) {
        double ratio = (t - 0.67) / 0.18;
        r = 0;
        g = static_cast<unsigned char>(255.0 * 0.40 * ratio);
        b = static_cast<unsigned char>(255.0 * (0.60 + 0.40 * ratio));
    } else {
        double ratio = (t - 0.85) / 0.15;
        r = static_cast<unsigned char>(255.0 * ratio);
        g = static_cast<unsigned char>(255.0 * (0.40 + 0.60 * ratio));
        b = 255;
    }
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank;
    int size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int valid = 1;
    int w = 0;
    int h = 0;
    int k = 0;
    double cR = 0.0;
    double cI = 0.0;
    double vW = 0.0;
    std::string outputFile;

    if (rank == 0) {
        if (argc < 8) {
            std::cerr << "Usage: ./mpi <w> <h> <k> <cR> <cI> <vW> "
                         "<output.jpg> > <output.txt>\n";
            valid = 0;
        } else {
            try {
                size_t parsed;
                w = std::stoi(argv[1], &parsed);
                if (argv[1][parsed] != '\0') {
                    valid = 0;
                }
                h = std::stoi(argv[2], &parsed);
                if (argv[2][parsed] != '\0') {
                    valid = 0;
                }
                k = std::stoi(argv[3], &parsed);
                if (argv[3][parsed] != '\0') {
                    valid = 0;
                }
                cR = std::stod(argv[4], &parsed);
                if (argv[4][parsed] != '\0') {
                    valid = 0;
                }
                cI = std::stod(argv[5], &parsed);
                if (argv[5][parsed] != '\0') {
                    valid = 0;
                }
                vW = std::stod(argv[6], &parsed);
                if (argv[6][parsed] != '\0') {
                    valid = 0;
                }
                outputFile = argv[7];
            } catch (const std::exception &) {
                valid = 0;
            }
            if (!valid) {
                std::cerr << "Error: invalid numeric input.\n";
            } else if (w <= 0 || h <= 0 || k <= 0 || vW <= 0.0) {
                valid = 0;
                std::cerr << "Error: w, h, k, vW must be > 0\n";
            }
        }
    }

    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!valid) {
        MPI_Finalize();
        return 1;
    }
    MPI_Bcast(&w, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&h, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&cR, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&cI, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&vW, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int start = h * rank / size;
    int end = h * (rank + 1) / size;
    int localBytes = (end - start) * w * 3;
    std::vector<unsigned char> local(localBytes);
    std::vector<unsigned char> image;
    std::vector<int> recvcounts;
    std::vector<int> displs;

    if (rank == 0) {
        image.resize(w * h * 3);
        recvcounts.resize(size);
        displs.resize(size);
        for (int process = 0; process < size; ++process) {
            int processStart = h * process / size;
            int processEnd = h * (process + 1) / size;
            recvcounts[process] = (processEnd - processStart) * w * 3;
            displs[process] = processStart * w * 3;
        }
    }

    double vH = vW * static_cast<double>(h) / static_cast<double>(w);
    MPI_Barrier(MPI_COMM_WORLD);
    double computeStart = MPI_Wtime();

    for (int y = start; y < end; ++y) {
        for (int x = 0; x < w; ++x) {
            double cr = cR - vW / 2.0 + ((x + 0.5) / w) * vW;
            double ci = cI + vW / 2.0 + ((y + 0.5) / h) * vH;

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

            unsigned char r = 0;
            unsigned char g = 0;
            unsigned char b = 0;
            if (n < k) {
                double abs_z = std::sqrt(zr * zr + zi * zi);
                double s =
                    static_cast<double>(n) - std::log2(std::log(abs_z)) + 4.0;
                double t = std::pow(std::log(1.0 + s) / std::log(1.0 + k), 0.5);

                t = std::min(1.0, std::max(0.0, t));
                getColorPalete(t, r, g, b);
            }

            unsigned char *pixel = &local[((y - start) * w + x) * 3];
            pixel[2] = r;
            pixel[1] = g;
            pixel[0] = b;
        }
    }

    double localCompute = MPI_Wtime() - computeStart;
    double processing = 0.0;
    MPI_Reduce(&localCompute, &processing, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);
    MPI_Gatherv(local.data(), localBytes, MPI_UNSIGNED_CHAR,
                rank == 0 ? image.data() : nullptr,
                rank == 0 ? recvcounts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr, MPI_UNSIGNED_CHAR, 0,
                MPI_COMM_WORLD);

    double output = 0.0;
    int writeSucceeded = 1;
    if (rank == 0) {
        double outputStart = MPI_Wtime();
        cv::Mat mat(h, w, CV_8UC3, image.data());
        try {
            writeSucceeded = cv::imwrite(outputFile, mat) ? 1 : 0;
        } catch (const cv::Exception &) {
            writeSucceeded = 0;
        }
        output = MPI_Wtime() - outputStart;
        if (!writeSucceeded) {
            std::cerr << "Error: failed to write JPG.\n";
        }
    }

    MPI_Bcast(&writeSucceeded, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!writeSucceeded) {
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        std::cout << "================ Mandelbrot Fractal Rendering "
                     "================\n";
        std::cout << "Program Type : Open MPI\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Width        : " << w << "\n";
        std::cout << "Height       : " << h << "\n";
        std::cout << "Max Iteration: " << k << "\n";
        std::cout << "Center Real  : " << cR << "\n";
        std::cout << "Center Imag  : " << cI << "\n";
        std::cout << "View Width   : " << vW << "\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Timing (ms)\n";
        std::cout << "  Processing : "
                  << static_cast<long long>(processing * 1000.0) << "\n";
        std::cout << "  Output     : "
                  << static_cast<long long>(output * 1000.0) << "\n";
        std::cout << "======================================================\n";
    }

    MPI_Finalize();
    return 0;
}
