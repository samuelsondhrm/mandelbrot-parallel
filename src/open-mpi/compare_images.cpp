#include <iostream>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <expected.jpg> <actual.jpg>\n";
        return 2;
    }

    const cv::Mat expected = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
    const cv::Mat actual = cv::imread(argv[2], cv::IMREAD_UNCHANGED);
    if (expected.empty() || actual.empty()) {
        std::cerr << "Could not decode both images.\n";
        return 1;
    }
    if (expected.size() != actual.size() || expected.type() != actual.type()) {
        std::cerr << "Decoded image metadata differs.\n";
        return 1;
    }
    if (cv::norm(expected, actual, cv::NORM_INF) != 0.0) {
        std::cerr << "Decoded pixels differ.\n";
        return 1;
    }
    return 0;
}
